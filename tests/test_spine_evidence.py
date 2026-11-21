"""Mocked multi-view catalogue and publisher evidence."""
from app import catalogue, pipeline
from app.pricing import books


def test_short_crop_title_requires_a_unique_equal_title_and_full_author(tmp_path, monkeypatch):
    spine = dict(box_2d=[0, 0, 100, 800], pose="horizontal", legibility="legible",
                 visible_text="Fieldwork / Notes from the garden / Mira Cole", title_text="Fieldwork / Notes from the garden",
                 author_text="Mira Cole", publisher_text=None, edition_cues=[], cut_off=False, confidence=.9)
    read = {"frame_id": "f", "reading": {"spines": [spine], "notes": ""}}
    check = {"results": {"0": {"verified": False, "verifier_text": "FIELDWORK"}}}
    docs = [dict(key="/a", title="Fieldwork", author_name=["Mira Cole"], edition_count=2)]
    monkeypatch.setattr(catalogue, "search", lambda *a, **kw: {"docs": docs, "source": "fixture"})
    matches = lambda: pipeline.catalogue_stage(tmp_path, read, offline=True, verify_record=check)["matches"]
    assert matches()["0"]["work_key"] == "/a"
    docs.append({**docs[0], "key": "/b"})
    assert not matches()
    docs[1]["edition_count"] = 0
    assert matches()["0"]["work_key"] == "/a"
    docs[0]["author_name"] = ["Mira Hayes"]
    assert not matches()


def test_alternative_imprint_requires_a_supported_sighting():
    book = {"observed": {"publisher_text": "Oak"}, "sightings": [
        {"publisher_text": "Oak"}, {"publisher_text": "Elm", "text_verified": True},
        {"publisher_text": "Ash", "text_verified": False}]}
    assert books._publisher_evidence(book) == "Oak / Elm"
