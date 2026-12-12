"""Навчання моделей для прототипу «Перевір домен». Запуск один раз:
    python3 train_domain_models.py <тека_з_даними>
Потрібні у теці: FIMI_domains_dataset_v0.3.csv, r_monitor_live_train.csv, r5_ua_brands.csv,
features.py, level5_collect.py. Результат: domain_check_models.joblib (поруч із цим файлом)."""
import os, sys
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DATA = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, DATA)
import features as FT
import level5_collect as V

PAGE = ['ns_cloudflare', 'has_mx', 'wordpress', 'has_about', 'has_contact', 'has_imprint', 'has_privacy',
        'any_tracking_id', 'author_meta', 'byline_marks', 'n_ext_link_hosts']
CDN = {13335, 16509, 15169, 54113, 20940, 8075, 14618}
LAUNDER = 'Storm-1516 laundering (real outlets)'


def reputation_tables(LT):
    fk = LT[LT.label == 1]
    asn_int = pd.to_numeric(LT.asn, errors='coerce')
    ip_f = fk[~pd.to_numeric(fk.asn, errors='coerce').isin(CDN)].ip.value_counts().to_dict()
    ip_g = LT[(LT.label == 0) & ~asn_int.isin(CDN)].ip.value_counts().to_dict()
    id_f, id_net = {}, {}
    for s, net in zip(fk.tracking_ids, fk.network):
        if not isinstance(s, str):
            continue
        for t in s.split(';'):
            if t and not t.startswith('UA-26575989'):
                id_f[t] = id_f.get(t, 0) + 1
                id_net.setdefault(t, net)
    ip_net = fk.groupby('ip').network.agg(lambda x: x.mode().iat[0]).to_dict()
    prior = float(LT.label.mean())

    def rate(col):
        g = LT.groupby(LT[col].astype(str)).label.agg(['sum', 'count'])
        return ((g['sum'] + 5 * prior) / (g['count'] + 5)).to_dict()
    return dict(ip_f=ip_f, ip_g=ip_g, id_f=id_f, id_net=id_net, ip_net=ip_net, prior=prior,
                asn_r=rate('asn'), ns_r=rate('ns_provider'), cdn=CDN)


def rep_row(r, R, self_label=None):
    try:
        cdn = int(float(r.get('asn'))) in R['cdn']
    except (TypeError, ValueError):
        cdn = False
    ip = r.get('ip') if isinstance(r.get('ip'), str) and not cdn else None
    own_f = 1 if self_label == 1 else 0
    own_g = 1 if self_label == 0 else 0
    ids = [t for t in str(r.get('tracking_ids') or '').split(';') if t and t != 'nan']
    return dict(rep_ip_fakes=max(0, R['ip_f'].get(ip, 0) - own_f) if ip else 0,
                rep_ip_genuine=max(0, R['ip_g'].get(ip, 0) - own_g) if ip else 0,
                rep_id_fakes=sum(max(0, R['id_f'].get(t, 0) - own_f) for t in ids),
                rep_asn_rate=R['asn_r'].get(str(r.get('asn')), R['prior']),
                rep_ns_rate=R['ns_r'].get(str(r.get('ns_provider')), R['prior']))


def main():
    V3 = pd.read_csv(os.path.join(DATA, 'FIMI_domains_dataset_v0.3.csv'))
    LT = pd.read_csv(os.path.join(DATA, 'r_monitor_live_train.csv'))
    main_ = V3[V3.network != LAUNDER].reset_index(drop=True)
    BR = FT.BrandIndex(V3[V3.label == 0].domain.tolist())
    XN = FT.build_matrix(main_.domain, BR)
    gN = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight='balanced',
                                        random_state=42).fit(XN, main_.label)
    cN = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                       LogisticRegression(max_iter=3000, C=2.0, class_weight='balanced')).fit(main_.domain, main_.label)
    R = reputation_tables(LT)
    Xp = pd.concat([LT[PAGE].apply(pd.to_numeric, errors='coerce').reset_index(drop=True),
                    pd.DataFrame([rep_row(r, R, r['label']) for _, r in LT.iterrows()])], axis=1)
    gP = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight='balanced',
                                        random_state=42).fit(Xp, LT.label)
    ua_var = {}
    for b in pd.read_csv(os.path.join(DATA, 'r5_ua_brands.csv')).domain:
        for d in V.variants(b):
            ua_var.setdefault(d, b)
    known = {d: (int(l), n) for d, l, n in zip(V3.domain, V3.label, V3.network)}
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'domain_check_models.joblib')
    joblib.dump(dict(version='0.3', gN=gN, cN=cN, gP=gP, name_cols=list(XN.columns), page_cols=list(Xp.columns),
                     BR=BR, R=R, ua_var=ua_var, known=known), out, compress=3)
    print('saved', out, round(os.path.getsize(out) / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
