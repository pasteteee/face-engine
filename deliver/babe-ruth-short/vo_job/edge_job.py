# Run on the PC: python edge_job.py  -> out/<lang>_<id>_<k>.mp3 + out/<lang>_<id>_<k>.json (word boundaries, seconds)
import asyncio, json, os, edge_tts
V = {'en': 'en-US-AndrewNeural', 'ru': 'ru-RU-DmitryNeural'}
job = json.load(open(os.path.join(os.path.dirname(__file__), 'vo_job.json'), encoding='utf-8'))
out = os.path.join(os.path.dirname(__file__), 'out'); os.makedirs(out, exist_ok=True)
async def one(j):
    base = f"{out}/{j['lang']}_{j['id']}_{j['k']}"
    try: c = edge_tts.Communicate(j['text'], V[j['lang']], rate=j['rate'], boundary='WordBoundary')
    except TypeError: c = edge_tts.Communicate(j['text'], V[j['lang']], rate=j['rate'])
    words = []
    with open(base + '.mp3', 'wb') as f:
        async for ch in c.stream():
            if ch['type'] == 'audio': f.write(ch['data'])
            elif ch['type'] == 'WordBoundary': words.append([ch['text'], ch['offset'] / 1e7, (ch['offset'] + ch['duration']) / 1e7])
    json.dump(words, open(base + '.json', 'w', encoding='utf-8'), ensure_ascii=False)
async def main():
    for j in job:
        for attempt in range(4):
            try: await one(j); break
            except Exception as e: print('retry', j['id'], e); await asyncio.sleep(2)
    print('done', len(job))
asyncio.run(main())
