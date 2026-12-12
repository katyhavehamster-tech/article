"""Прототип «Перевір домен»: домен або посилання → оцінка ризику й пояснення українською.
Використання:
    python3 domain_check.py kyiv-news24.com            # повна перевірка (DNS, сторінка, реєстрація)
    python3 domain_check.py kyiv-news24.com --offline  # лише назва
    from domain_check import check; check('https://...')['text']

Оцінка - це сигнал для ручної перевірки, а не вирок. При низькій частці фейків серед усіх доменів
(близько 0,1 %) навіть висока оцінка означає, що більшість позначених доменів буде справжніми.
Методика: Вітвіцька К. Е., «Назва домену чи головна сторінка…» (2026)."""
import datetime
import time
import os
import re
import sys

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import features as FT  # noqa: E402
from train_domain_models import PAGE, rep_row  # noqa: E402

_M = None
NETWORK_UA = {
    'Portal Kombat': 'Portal Kombat («Правда»)', 'RRN/Doppelganger': 'Doppelganger (RRN)',
    'CopyCop/Storm-1516': 'CopyCop (Storm-1516)',
}


def models():
    global _M
    if _M is None:
        _M = joblib.load(os.path.join(HERE, 'domain_check_models.joblib'))
    return _M


def normalize(s):
    s = s.strip().lower()
    s = re.sub(r'^[a-z]+://', '', s).split('/')[0].split('?')[0].split('#')[0].split(':')[0]
    s = s.removeprefix('www.')
    try:
        s = s.encode('idna').decode() if any(ord(c) > 127 for c in s) else s
    except UnicodeError:
        pass
    e = FT.EXTRACT(s)
    return f'{e.domain}.{e.suffix}' if e.suffix else s


def nearest_brand(sld, reg, BR):
    import Levenshtein
    if sld in BR.by_sld and BR.by_sld[sld] != reg:
        return BR.by_sld[sld]
    for t in sld.split('-'):
        if t in BR.by_sld and BR.by_sld[t] != reg:
            return BR.by_sld[t]
    best, who = 3, None
    for b in BR.slds:
        if abs(len(b) - len(sld)) <= 2 and BR.by_sld[b] != reg:
            d = Levenshtein.distance(sld, b, score_cutoff=2)
            if 0 < d < best:
                best, who = d, BR.by_sld[b]
    return who


def name_part(domain, M):
    X = FT.build_matrix([domain], M['BR'])[M['name_cols']]
    p = float((M['gN'].predict_proba(X)[0, 1] + M['cN'].predict_proba([domain])[0, 1]) / 2)
    f = X.iloc[0]
    e = FT.EXTRACT(domain)
    reasons = []
    ua = M['ua_var'].get(domain)
    if ua:
        reasons.append(f'назва схожа на домен українського ЗМІ {ua} (варіант написання або іншої зони)')
    elif f.brand_tld_swap or f.brand_typo or f.brand_combo:
        b = nearest_brand(e.domain, domain, M['BR'])
        reasons.append(f'назва імітує відоме ЗМІ{" " + b if b else ""}')
    if f.place_plus_news:
        reasons.append('назва = місто/регіон + «новини»: шаблон мережі Portal Kombat')
    elif f.news_word:
        reasons.append('у назві є «новинне» слово (news, pravda, info тощо)')
    if f.tld_abused:
        reasons.append(f'доменна зона .{e.suffix} часто використовується для дешевих одноразових сайтів')
    if f.ideology_word:
        reasons.append('у назві є ідеологічно забарвлене слово')
    if f.random_like:
        reasons.append('назва схожа на випадковий набір літер')
    return p, int(FT.checklist_score(X).iat[0]), reasons


def online_part(domain, M):
    import level2_collect as L
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(3)
    fd = ex.submit(L.collect_one, domain, sources=('dns',), pause=0)
    fl = ex.submit(L.live_page, domain)
    fr = ex.submit(L.get, f'https://rdap.org/domain/{domain}', timeout=(5, 10), tries=1, allow_redirects=True)

    def res(f, t, default):
        try:
            return f.result(timeout=t)
        except Exception:
            return default
    rec = res(fd, 20, {'domain': domain, 'dns': {'A_err': 'Timeout'}})
    t_live = time.time()
    rec['live'] = res(fl, 40, {'status': None})
    r = res(fr, max(1, 15 - (time.time() - t_live)), None)
    try:
        rec['rdap'] = L.parse_rdap(r.json()) if r is not None and r.status_code == 200 else {'_error': 'no rdap'}
    except Exception:
        rec['rdap'] = {'_error': 'bad rdap'}
    ex.shutdown(wait=False, cancel_futures=True)
    f = L.flatten(rec, snapshot_date=datetime.datetime.now(datetime.timezone.utc).isoformat())
    info, reasons, good = {}, [], []
    age = f.get('domain_age_days')
    if age is not None:
        info['age_days'] = int(age)
        if age < 90:
            reasons.append(f'домен зареєстровано нещодавно ({int(age)} дн. тому)')
        elif age > 3650:
            good.append(f'домену понад 10 років ({f["registered"][:10]})')
    if not f.get('dns_resolves'):
        err = (rec.get('dns') or {}).get('A_err')
        info['state'] = ('не працює (домену немає в DNS)' if err in ('NXDOMAIN', 'NoAnswer')
                         else 'DNS-перевірка не вдалася, оцінка лише за назвою')
        return None, info, reasons, good
    st = f.get('live_status')
    info['state'] = f'працює, HTTP {st}' if st else 'DNS є, сторінка не відповідає'
    if st is None or st >= 400 or f.get('has_about') is None:
        return None, info, reasons, good
    R = M['R']
    row = {k: f.get(k) for k in PAGE}
    rep = rep_row(f, R)
    X = pd.DataFrame([{**row, **rep}])[M['page_cols']].apply(pd.to_numeric, errors='coerce')
    p = float(M['gP'].predict_proba(X)[0, 1])
    if rep['rep_ip_fakes'] > 0:
        net = R['ip_net'].get(f.get('ip'))
        reasons.append(f'на тому ж IP ({f["ip"]}) розміщені {rep["rep_ip_fakes"]} відомих фейкових сайтів'
                       + (f' мережі {NETWORK_UA.get(net, net)}' if isinstance(net, str) else ''))
    if rep['rep_id_fakes'] > 0:
        reasons.append('той самий ідентифікатор аналітики/реклами, що й у відомих фейкових сайтів')
    missing = [n for k, n in [('has_about', '«Про нас»'), ('has_contact', 'контактів'),
                              ('has_imprint', 'вихідних даних/редакції'), ('has_privacy', 'політики конфіденційності')]
               if not f.get(k)]
    if len(missing) >= 3:
        reasons.append('на головній сторінці немає ' + ', '.join(missing))
    elif not missing:
        good.append('є сторінки «Про нас», контакти, вихідні дані й політика конфіденційності')
    if not f.get('byline_marks') and not f.get('author_meta'):
        reasons.append('у матеріалів немає підписів авторів')
    if (f.get('n_ext_link_hosts') or 0) <= 2:
        reasons.append('майже немає посилань на інші сайти')
    if f.get('any_tracking_id') and not rep['rep_id_fakes']:
        good.append('є власна вебаналітика')
    info.update(ip=f.get('ip'), hosting=f.get('asn_name'), registrar=f.get('registrar'))
    return p, info, reasons, good


def check(url, online=True):
    M = models()
    d = normalize(url)
    res = dict(domain=d, known=None)
    k = M['known'].get(d)
    if k:
        res['known'] = dict(fake=bool(k[0]), network=k[1])
    p_name, chk, r_name = name_part(d, M)
    p_page, info, r_page, good = (None, {}, [], [])
    if online:
        try:
            p_page, info, r_page, good = online_part(d, M)
        except Exception as e:  # мережа недоступна
            info = {'state': f'онлайн-перевірка не вдалася ({type(e).__name__})'}
    score = p_name if p_page is None else 0.3 * p_name + 0.7 * p_page
    if res['known'] and res['known']['fake']:
        level = 'відомий фейк'
    elif res['known']:
        level = 'справжнє ЗМІ (у довіднику)'
    else:
        level = 'високий' if score >= 0.8 else 'середній' if score >= 0.5 else 'низький'
    res.update(score=round(score, 3), p_name=round(p_name, 3), p_page=None if p_page is None else round(p_page, 3),
               checklist=chk, level=level, reasons=r_name + r_page, good=good, info=info)
    res['text'] = render(res)
    return res


def render(r):
    L = [f'🔎 {r["domain"]}']
    if r['known'] and r['known']['fake']:
        net = NETWORK_UA.get(r['known']['network'], r['known']['network'])
        L.append(f'⛔ Домен є у відкритих звітах про мережу {net}.')
    elif r['known']:
        L.append('✅ Це справжній (не підроблений) сайт ЗМІ з довідника. Бот перевіряє лише, чи не підробка сам домен, '
                 'а не достовірність видання чи окремої новини.')
    else:
        icon = {'високий': '🔴', 'середній': '🟠', 'низький': '🟢'}[r['level']]
        basis = 'назва + сторінка + інфраструктура' if r['p_page'] is not None else 'лише назва'
        L.append(f'{icon} Ризик: {r["level"]} ({round(100 * r["score"])} зі 100; основа: {basis}).')
    if r['info'].get('state'):
        L.append(f'Стан: {r["info"]["state"]}.')
    if r['reasons'] and not r['known']:
        L.append('Підозрілі ознаки:\n' + '\n'.join(f'• {x}' for x in r['reasons'][:6]))
    if r['good']:
        L.append('Ознаки справжнього ЗМІ:\n' + '\n'.join(f'• {x}' for x in r['good'][:4]))
    L.append('Це підказка для перевірки, а не вирок. Порівняйте адресу з офіційним сайтом ЗМІ й перевірте, '
             'чи є новина в інших джерелах.')
    return '\n\n'.join(L)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    for a in args or ['kyiv-news24.com']:
        print(check(a, online='--offline' not in sys.argv)['text'], '\n' + '-' * 40)
