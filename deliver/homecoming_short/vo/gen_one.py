"""Regenerate selected lines only. usage: python gen_one.py S7"""
import asyncio, sys, gen_edge
ids = set(sys.argv[1:])
async def main():
    import os
    for lang in ('en', 'ru'):
        os.makedirs(lang, exist_ok=True)
        for line in open(f'lines_{lang}.txt', encoding='utf-8'):
            if line.strip():
                sid, text = line.strip().split('|', 1)
                if sid in ids: await gen_edge.one(lang, sid, text)
asyncio.run(main())
