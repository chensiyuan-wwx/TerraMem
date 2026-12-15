"""Load the checked-in public split without any private experiment files."""
from __future__ import annotations

import json
from pathlib import Path


def _local_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Dataset path escapes its root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def public_rows(root):
    """Prefer the current indexed layout; also accept the older flat export."""
    root = Path(root).resolve()
    index = root / "metadata" / "history_index.json"
    if index.is_file():
        for entry in json.loads(index.read_text(encoding="utf-8")):
            doc = json.loads(_local_file(root, entry["qa_path"]).read_text(encoding="utf-8"))
            for row in doc["questions"]:
                yield {**row, "qa_id": row["question_id"],
                       **{k: entry[k] for k in ("history_id", "history_path", "domain", "modality")}}
    else:
        with _local_file(root, "data/qa.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def load_public_task(root, mode, domain=None, modality=None):
    from benchmark.dataset import QAItem, TaskData, _load_memeye_style

    if mode not in {"mcq", "openqa"}:
        raise ValueError(f"Unknown QA mode: {mode}")
    root = Path(root).resolve()
    histories, all_turns, items, ids = {}, [], [], set()
    for row in public_rows(root):
        if domain and row["domain"] != domain:
            continue
        if modality and row["modality"] != modality:
            continue
        key = row["history_path"]
        if key not in histories:
            path = _local_file(root, key)
            doc = json.loads(path.read_text(encoding="utf-8"))
            # Restrict visible history to dialogue text, image paths and chronology.
            # Never expose captions or private evidence annotations to a method.
            for session in doc["multi_session_dialogues"]:
                for turn in session["dialogues"]:
                    for image in turn.get("input_image", []):
                        _local_file(root, image)
                    for field in list(turn):
                        if field not in {"round", "user", "assistant", "input_image", "image_id"}:
                            del turn[field]
            turns = _load_memeye_style(doc, root, row["history_id"], str(path)).history
            turn_ids = [t.turn_id for t in turns]
            if len(turn_ids) != len(set(turn_ids)):
                raise ValueError(f"Duplicate round ID in {key}")
            histories[key] = turns
            all_turns.extend(turns)
        turns = histories[key]
        if not set(row["clue_rounds"]).issubset({t.turn_id for t in turns}):
            raise ValueError(f"History mismatch for {row['qa_id']}")
        if row["qa_id"] in ids:
            raise ValueError(f"Duplicate QA ID: {row['qa_id']}")
        ids.add(row["qa_id"])
        if not row.get("mcq_question") or not row.get("open_question") or not row.get("ground_truth"):
            raise ValueError(f"Missing question/reference for {row['qa_id']}")
        if set(row["options"]) != set("ABCD") or row["correct_option"] not in row["options"]:
            raise ValueError(f"Invalid options for {row['qa_id']}")
        mcq = mode == "mcq"
        items.append(QAItem(
            qa_id=row["qa_id"] if mcq else row["qa_id"] + "::openqa",
            question=row["mcq_question" if mcq else "open_question"],
            answer=row["correct_option" if mcq else "ground_truth"],
            options=row["options"] if mcq else None, clue_ids=row["clue_rounds"],
            x_tags=[row["target_X"]], y_tags=[row["target_Y"]], history=turns,
            raw=row, metadata={"group": row["modality"], "document_key": row["domain"],
                               "source_qa_id": row["qa_id"], "question_type": "mcq" if mcq else "open"},
        ))
    if not items:
        raise ValueError("No questions match the dataset/domain/modality selection")
    images = {image for t in all_turns for image in t.images}
    print(f"{len(items)} {mode} items, {len(histories)} histories, {len(images)} images")
    source = root / "metadata/history_index.json"
    if not source.is_file():
        source = root / "data/qa.jsonl"
    return TaskData("RS-MemBench", all_turns, items, str(source))
