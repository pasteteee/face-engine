"""Generate Short VO with edge-tts + word timings. usage: python gen_edge.py  (run in this folder)"""
import asyncio, json, sys, edge_tts
VOICES = {'en': 'en-US-AndrewNeural', 'ru': 'ru-RU-DmitryNeural'}
async def one(lang, sid, text):
    for attempt in range(8):
        try:
            c = edge_tts.Communicate(text, VOICES[lang], boundary='WordBoundary')
            audio = bytearray(); words = []
            async for ch in c.stream():
                if ch['type'] == 'audio': audio += ch['data']
                elif ch['type'] == 'WordBoundary':
                    s = ch['offset'] / 1e7; words.append([ch['text'], s, s + ch['duration'] / 1e7])
            if not audio: raise RuntimeError('no audio')
            open(f'{lang}/{sid}.mp3', 'wb').write(audio)
            json.dump(words, open(f'{lang}/{sid}.words.json', 'w', encoding='utf-8'), ensure_ascii=False)
            print(lang, sid, 'ok', len(words), 'words'); return
        except Exception as e:
            print(lang, sid, 'retry', attempt, e); await asyncio.sleep(2 + attempt * 2)
    sys.exit(f'FAILED {lang} {sid}')
async def main():
    import os
    for lang in ('en', 'ru'):
        os.makedirs(lang, exist_ok=True)
        for line in open(f'lines_{lang}.txt', encoding='utf-8'):
            if line.strip():
                sid, text = line.strip().split('|', 1); await one(lang, sid, text)
if __name__ == "__main__": asyncio.run(main())
