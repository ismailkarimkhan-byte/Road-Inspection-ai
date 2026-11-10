from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches

from scripts.animate_subject_decks import animate, plan_units


def _deck(tmp_path):
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[5])          # title only
    s.shapes.title.text = "A slide"
    pic_like = s.shapes.add_textbox(Inches(1), Inches(1), Inches(2), Inches(1))
    pic_like.name, pic_like.text_frame.text = "figure", "a figure"
    for part in ("card 1", "card 1 title", "card 2", "card 2 title"):
        sh = s.shapes.add_textbox(Inches(1), Inches(2), Inches(1), Inches(1))
        sh.name, sh.text_frame.text = part, part
    box = s.shapes.add_textbox(Inches(4), Inches(1), Inches(4), Inches(3))
    box.name = "notes"
    for i, t in enumerate(("first point", "second point")):
        p = box.text_frame.paragraphs[0] if i == 0 else box.text_frame.add_paragraph()
        p.text = t
        p._p.get_or_add_pPr().append(p._p.makeelement(qn("a:buChar"), {"char": "•"}))
    path = tmp_path / "d.pptx"
    prs.save(path)
    return path


def test_plan_puts_visuals_first_then_cards_and_bullets_per_click(tmp_path):
    slide = Presentation(_deck(tmp_path)).slides[0]
    units = plan_units(slide)
    assert [u.on_click for u in units] == [False, True, True, True, True]
    assert len(units[1].targets) == 2                       # a card and its title appear together
    assert units[3].targets[0][1] == 0 and units[4].targets[0][1] == 1   # one bullet paragraph per click


def test_animate_writes_valid_timing_and_transition(tmp_path):
    path = _deck(tmp_path)
    assert animate(path) == [(1, 4)]
    sld = Presentation(path).slides[0]._element
    children = [c.tag.split("}")[1] for c in sld]
    assert children.index("transition") < children.index("timing")
    timing = sld.find(qn("p:timing"))
    ids = [int(e.get("id")) for e in timing.iter(qn("p:cTn"))]
    assert len(ids) == len(set(ids))                        # every timing node id is unique
    shape_ids = {int(e.get("id")) for e in sld.iter(qn("p:cNvPr"))}
    targets = {int(e.get("spid")) for e in timing.iter(qn("p:spTgt"))}
    assert targets <= shape_ids                             # every animation points at a real shape
    assert sum(1 for _ in timing.iter(qn("p:par"))) > 5


def test_running_twice_does_not_stack_animations(tmp_path):
    path = _deck(tmp_path)
    animate(path)
    animate(path)
    sld = Presentation(path).slides[0]._element
    assert len(sld.findall(qn("p:timing"))) == 1 and len(sld.findall(qn("p:transition"))) == 1
