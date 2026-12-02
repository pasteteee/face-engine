# Generates Apollo 11 Short voiceover with edge-tts (same voices as the Videos projects).
# usage: python gen_edge.py   -> writes en/<id>.mp3, ru/<id>.mp3 and en/words.json, ru/words.json next to this file
import asyncio, json, os, sys
import edge_tts
HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(os.path.join(HERE, 'lines.json'), encoding='utf-8'))
VOICES = {'en': 'en-US-AndrewNeural', 'ru': 'ru-RU-DmitryNeural'}
PUNCH = {'L3', 'L10'}
async def one(lang, id_, text):
    rate = '-8%' if id_ in PUNCH else '+0%'
    c = edge_tts.Communicate(text, VOICES[lang], rate=rate, boundary='WordBoundary')
    words = []; out = os.path.join(HERE, lang, f'{id_}.mp3')
    with open(out, 'wb') as f:
        async for ch in c.stream():
            if ch['type'] == 'audio': f.write(ch['data'])
            elif ch['type'] == 'WordBoundary':
                words.append([ch['text'], ch['offset'] / 1e7, (ch['offset'] + ch['duration']) / 1e7])
    return words
async def main():
    for lang in ('en', 'ru'):
        os.makedirs(os.path.join(HERE, lang), exist_ok=True); meta = {}
        for id_, en, ru in L:
            for attempt in range(4):
                try: meta[id_] = await one(lang, id_, en if lang == 'en' else ru); break
                except Exception as e:
                    print('retry', lang, id_, e); await asyncio.sleep(2 * (attempt + 1))
            print(lang, id_, len(meta.get(id_, [])), 'words')
        json.dump(meta, open(os.path.join(HERE, lang, 'words.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
asyncio.run(main())
