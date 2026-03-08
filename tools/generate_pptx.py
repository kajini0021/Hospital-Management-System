#!/usr/bin/env python3
"""
generate_pptx.py

Simple script to convert the `slides/speaker_notes.md` file into a PPTX file with speaker notes.

Usage:
  python tools/generate_pptx.py output.pptx

Notes:
- Requires `python-pptx` (install with `pip install python-pptx`).
- If you want the architecture/dashboard images included, place them in `assets/architecture.png` and `assets/dashboard_mockup.png`.
"""
import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt


def read_slides(md_path: Path):
    text = md_path.read_text(encoding='utf-8')
    # Split slides on lines that start with '## '
    slides = []
    current = None
    for line in text.splitlines():
        if line.startswith('## '):
            if current:
                slides.append(current)
            current = {'title': line[3:].strip(), 'body': []}
        else:
            if current is None:
                continue
            current['body'].append(line)
    if current:
        slides.append(current)
    # join bodies
    for s in slides:
        s['body'] = '\n'.join(s['body']).strip()
    return slides


def add_slide(prs, title, body, image_path=None):
    slide_layout = prs.slide_layouts[5]
    slide = prs.slides.add_slide(slide_layout)
    title_box = slide.shapes.title
    title_box.text = title
    left = Inches(0.5)
    top = Inches(1.3)
    width = Inches(9)
    height = Inches(4.5)
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.font.size = Pt(14)
    p.text = body
    if image_path and image_path.exists():
        try:
            slide.shapes.add_picture(str(image_path), Inches(7), Inches(1.5), width=Inches(2.5))
        except Exception:
            pass
    # speaker notes
    notes = slide.notes_slide.notes_text_frame
    notes.text = body


def main():
    if len(sys.argv) < 2:
        print('Usage: python tools/generate_pptx.py output.pptx')
        sys.exit(1)
    out_path = Path(sys.argv[1])
    md_path = Path('slides/speaker_notes.md')
    if not md_path.exists():
        print('slides/speaker_notes.md not found')
        sys.exit(1)
    slides = read_slides(md_path)
    prs = Presentation()
    # remove default slide
    if prs.slides:
        r = prs.slides._sldIdLst
        if len(r) > 0:
            del r[0]
    # Optional images
    assets_dir = Path('assets')
    arch_img = assets_dir / 'architecture.png'
    dash_img = assets_dir / 'dashboard_mockup.png'
    for s in slides:
        img = None
        # attach architecture image to architecture slide
        if 'Architecture' in s['title'] or 'Architecture Diagram' in s['title']:
            img = arch_img
        if 'Dashboard' in s['title']:
            img = dash_img
        add_slide(prs, s['title'], s['body'], image_path=img)
    prs.save(out_path)
    print('Saved', out_path)


if __name__ == '__main__':
    main()
