import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape

COLOR = {"강력": "ResolveColorRed", "쓸만": "ResolveColorBlue", "주의": "ResolveColorYellow"}


def sec(t):
    s = 0
    for x in str(t).split(":"):
        s = s * 60 + float(x)
    return s


def tc(frames, fps):
    f = frames % fps
    s = frames // fps
    return f"{s // 3600:02}:{s // 60 % 60:02}:{s % 60:02}:{f:02}"


def edl(data, fps, start_hour=1):
    base = start_hour * 3600 * fps
    lines = [f"TITLE: {Path(data['video']).stem} highlights", "FCM: NON-DROP FRAME", ""]
    for n, it in enumerate(sorted(data["items"], key=lambda x: sec(x["start"])), 1):
        a = base + round(sec(it["start"]) * fps)
        dur = max(1, round((sec(it["end"]) - sec(it["start"])) * fps))
        name = f"[{it['rank']}] {it['title']}".replace("|", "/")
        lines += [f"{n:03}  001      V     C        {tc(a, fps)} {tc(a + 1, fps)} {tc(a, fps)} {tc(a + 1, fps)}  ",
                  f" |C:{COLOR.get(it['rank'], 'ResolveColorGreen')} |M:{name} |D:{dur}", ""]
    return "\n".join(lines)


def fcpxml(data, fps, pad, total):
    fd = f"1/{fps}s"
    r = lambda s: f"{round(s * fps)}/{fps}s"
    src = "file:///" + quote(str(Path(data["video"]).resolve()).replace("\\", "/"), safe="/:")
    name = Path(data["video"]).stem
    clips, off = [], 0.0
    for it in sorted(data["items"], key=lambda x: sec(x["start"])):
        if it["rank"] == "주의":
            continue
        a = max(0.0, sec(it["start"]) - pad)
        b = min(total, sec(it["end"]) + pad)
        title = escape(f"[{it['rank']}] {it['title']}", {'"': "&quot;"})
        note = escape(it.get("note", ""), {'"': "&quot;"})
        clips.append(
            f'        <asset-clip ref="r2" name="{title}" offset="{r(off + 3600)}" start="{r(a)}" duration="{r(b - a)}" '
            f'format="r1" tcFormat="NDF">\n'
            f'          <marker start="{r(sec(it["start"]))}" duration="{fd}" value="{title}" note="{note}"/>\n'
            f'        </asset-clip>')
        off += round((b - a) * fps) / fps
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="FFVideoFormat1080p{fps}" frameDuration="{fd}" width="1920" height="1080"/>
    <asset id="r2" name="{escape(name)}" start="0/1s" duration="{r(total)}" hasVideo="1" hasAudio="1" format="r1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="{src}"/>
    </asset>
  </resources>
  <library>
    <event name="stream-writer">
      <project name="{escape(name)} 하이라이트">
        <sequence format="r1" duration="{r(off)}" tcStart="{r(3600)}" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
{chr(10).join(clips)}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
''', off, len(clips)


def _cuts(data, fps, pad, total):
    out = []
    for it in sorted(data["items"], key=lambda x: sec(x["start"])):
        if it["rank"] == "주의":
            continue
        a = round(max(0.0, sec(it["start"]) - pad) * fps)
        b = round(min(total, sec(it["end"]) + pad) * fps)
        out.append((it, a, b))
    return out


def cut_edl(data, fps, pad, total, start_hour=1):
    clip = Path(data["video"]).name
    rec = start_hour * 3600 * fps
    lines = [f"TITLE: {Path(data['video']).stem} highlights", "FCM: NON-DROP FRAME", ""]
    for n, (it, a, b) in enumerate(_cuts(data, fps, pad, total), 1):
        d = b - a
        lines += [f"{n:03}  AX       AA/V  C        {tc(a, fps)} {tc(b, fps)} {tc(rec, fps)} {tc(rec + d, fps)}",
                  f"* FROM CLIP NAME: {clip}",
                  f"* COMMENT: [{it['rank']}] {it['title']}", ""]
        rec += d
    return "\n".join(lines)


def fcp7(data, fps, pad, total, audio_tracks=4):
    name = escape(Path(data["video"]).stem)
    url = "file://localhost/" + quote(str(Path(data["video"]).resolve()).replace("\\", "/"), safe="/:")
    tot = round(total * fps)
    rate = f"<rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>"
    filedef = (f'<file id="file-1"><name>{escape(Path(data["video"]).name)}</name><pathurl>{url}</pathurl>{rate}'
               f'<duration>{tot}</duration><media><video><samplecharacteristics>{rate}<width>1920</width><height>1080</height>'
               f'</samplecharacteristics></video><audio><channelcount>2</channelcount></audio></media></file>')
    cuts = _cuts(data, fps, pad, total)
    v, aud = [], {k: [] for k in range(1, audio_tracks + 1)}
    pos = 0
    for n, (it, a, b) in enumerate(cuts, 1):
        title = escape(f"[{it['rank']}] {it['title']}")
        note = escape(it.get("note", ""))
        f = filedef if n == 1 else '<file id="file-1"/>'
        mk = (f"<marker><name>{title}</name><comment>{note}</comment>"
              f"<in>{round(sec(it['start']) * fps)}</in><out>-1</out></marker>")
        v.append(f'<clipitem id="v{n}"><name>{title}</name><duration>{tot}</duration>{rate}<start>{pos}</start>'
                 f'<end>{pos + b - a}</end><in>{a}</in><out>{b}</out>{f}{mk}</clipitem>')
        for k in aud:
            aud[k].append(f'<clipitem id="a{k}_{n}"><name>{title}</name><duration>{tot}</duration>{rate}<start>{pos}</start>'
                          f'<end>{pos + b - a}</end><in>{a}</in><out>{b}</out><file id="file-1"/>'
                          f'<sourcetrack><mediatype>audio</mediatype><trackindex>{k}</trackindex></sourcetrack></clipitem>')
        pos += b - a
    atr = "".join(f"<track>{''.join(x)}</track>" for x in aud.values())
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="5"><sequence id="seq-1">'
            f'<name>{name} 하이라이트</name><duration>{pos}</duration>{rate}'
            f'<timecode>{rate}<string>01:00:00:00</string><frame>{3600 * fps}</frame><displayformat>NDF</displayformat></timecode>'
            f'<media><video><format><samplecharacteristics>{rate}<width>1920</width><height>1080</height></samplecharacteristics></format>'
            f'<track>{"".join(v)}</track></video><audio>{atr}</audio></media></sequence></xmeml>\n')


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("highlights")
    p.add_argument("--pad", type=float, default=2.0, help="러프컷 구간 앞뒤 여유(초)")
    a = p.parse_args()
    hp = Path(a.highlights)
    data = json.loads(hp.read_text(encoding="utf-8"))
    fps = int(data.get("fps", 60))
    total = float(data.get("duration") or max(sec(i["end"]) for i in data["items"]) + 60)
    (hp.parent / "highlights_markers.edl").write_text(edl(data, fps), encoding="utf-8")
    x, length, n = fcpxml(data, fps, a.pad, total)
    (hp.parent / "highlights.fcpxml").write_text(x, encoding="utf-8")
    print(f"마커 {len(data['items'])}개 → {hp.parent / 'highlights_markers.edl'}")
    (hp.parent / "highlights_fcp7.xml").write_text(fcp7(data, fps, a.pad, total), encoding="utf-8")
    (hp.parent / "highlights_cuts.edl").write_text(cut_edl(data, fps, a.pad, total), encoding="utf-8")
    print(f"러프컷 {n}개 구간, 총 {int(length // 60)}분 {int(length % 60)}초 → {hp.parent / 'highlights.fcpxml'}")


if __name__ == "__main__":
    main()