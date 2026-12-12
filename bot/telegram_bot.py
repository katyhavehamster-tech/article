"""Мінімальний Telegram-бот «Перевір домен». Токен від @BotFather у змінній середовища BOT_TOKEN.
    pip install python-telegram-bot==21.* scikit-learn joblib pandas dnspython tldextract wordninja geonamescache rapidfuzz levenshtein requests
    BOT_TOKEN=... python3 telegram_bot.py
Надішліть боту посилання або домен, або команду /check <домен>. Бот бере лише домен із повідомлення
й робить пасивні запити (DNS, RDAP, головна сторінка). Можна вбудувати функцію check() у бот перевірки новин:
спершу оцінити джерело за доменом, потім передати текст новини мовній моделі."""
import asyncio
import os
import re

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from domain_check import check

URL_RE = re.compile(r'(?:https?://)?(?:[\w\-а-яіїєґ]+\.)+[a-zа-яіїєґ]{2,}(?:/\S*)?', re.I)


async def start(update: Update, _: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text('Надішліть посилання або домен новинного сайту, і я оціню, чи схожий він '
                                    'на фейковий сайт російських мереж впливу (Portal Kombat, Doppelganger, CopyCop).')


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = ' '.join(ctx.args) if ctx.args else (update.message.text or '')
    found = URL_RE.findall(text)[:3]
    if not found:
        await update.message.reply_text('Не бачу домену. Приклад: /check kyiv-news24.com')
        return
    for u in found:
        res = await asyncio.to_thread(check, u)
        await update.message.reply_text(res['text'])


def main():
    app = Application.builder().token(os.environ['BOT_TOKEN']).build()
    app.add_handler(CommandHandler('start', start))
    app.add_handler(CommandHandler('check', on_text))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling()


if __name__ == '__main__':
    main()
