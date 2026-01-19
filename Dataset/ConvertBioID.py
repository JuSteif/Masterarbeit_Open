#!/usr/bin/env python3
"""
Export BioID (BigBio KB) -> JSON

Ausgabe: bioid_bigbio_kb.json
Format pro Record:
{
  "id": <int>,
  "text": <str>,
  "gold_entities": [{"start": int, "end": int, "label": str}, ...]
}

Hinweis:
- Der offizielle BigBio-Loader für BioID definiert keinen Test-Split (nur "train").
  Wir exportieren deshalb *alle* Beispiele. Das entspricht der Logik im BigBio-Skript.
"""

import os
import json
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List, Iterator, Tuple, Optional

import pandas as pd
import bioc  # pip install bioc


# --------- Mappings & Hilfsfunktionen (wie im BigBio-Loader) ---------

ENTITY_TYPES_NOT_NORMALIZED = {
    "cell", "gene", "molecule", "protein", "subcellular", "tissue", "organism",
}

DB_NAME_TO_ENTITY_TYPE = {
    "BAO": "assay",
    "CHEBI": "chemical",
    "CL": "cell",
    "Corum": "protein",
    "GO": "gene",
    "PubChem": "chemical",
    "Rfam": "rna",
    "Uberon": "anatomy",
    "Cellosaurus": "cellline",
    "NCBI gene": "gene",
    "NCBI taxon": "species",
    "Uniprot": "protein",
}


def get_entity(normalization: str) -> Tuple[str, List[Dict]]:
    """
    Entspricht der Logik `get_entity()` aus bigbio/bioid:
    - Zerlegt Normalisierung (z.B. "Uberon:UBERON:0001891" oder "NCBI gene:9341" oder "CVCL_6412|CL")
    - Liefert (entity_type, normalized_list[{db_name, db_id}])
    """
    db_name_ids = normalization.split(":")
    db_ids: Optional[List[str]] = None

    if len(db_name_ids) == 1:
        db_name = "Cellosaurus"
        db_ids = db_name_ids[0].split("|")
    else:
        if db_name_ids[0] == "CVCL_6412|CL":
            db_name = "Cellosaurus"
            db_ids = ["CVCL_6412"]
        else:
            db_name = db_name_ids[0]
            if db_name not in ENTITY_TYPES_NOT_NORMALIZED:
                db_id_idx = 2 if db_name == "Uberon" else 1
                db_ids = [part.split(":")[db_id_idx] for part in normalization.split("|")]

    normalized = [{"db_name": db_name, "db_id": i} for i in db_ids] if db_ids is not None else []
    entity_type = db_name if db_name in ENTITY_TYPES_NOT_NORMALIZED else DB_NAME_TO_ENTITY_TYPE[db_name]
    return entity_type, normalized


def _ensure_bioid_root(user_path: Path) -> Path:
    """
    Akzeptiert:
      - Pfad zu BioIDtraining_2.tar.gz
      - Pfad zu einem Ordner, der 'BioIDtraining_2/' enthält (oder selbst dieser Ordner ist)
    Gibt den Pfad zu 'BioIDtraining_2/' zurück.
    """
    if user_path.is_file() and user_path.suffixes[-2:] == [".tar", ".gz"]:
        tmpdir = Path(tempfile.mkdtemp(prefix="bioid_"))
        with tarfile.open(user_path, "r:gz") as tar:
            tar.extractall(tmpdir)
        root = tmpdir
    else:
        root = user_path

    if root.name == "BioIDtraining_2":
        return root
    candidate = root / "BioIDtraining_2"
    if candidate.is_dir():
        return candidate
    for p in root.iterdir():
        if p.is_dir() and p.name == "BioIDtraining_2":
            return p
    raise FileNotFoundError(f"Konnte 'BioIDtraining_2' unter {user_path} nicht finden.")


def iter_bioid_kb(local_root: Path) -> Iterator[Dict]:
    """
    Erzeugt BigBio-KB-ähnliche Beispiele aus lokalem BioID:
      - Text kommt aus BioC-XMLs (caption_bioc/*.xml)
      - Entitäten/Offsets kommen aus annotations.csv (wegen Offset-Issues in BioC)
    """
    base = _ensure_bioid_root(local_root)
    text_dir = base / "caption_bioc"
    ann_csv = base / "annotations.csv"

    if not text_dir.is_dir():
        raise FileNotFoundError(f"Fehlender Ordner: {text_dir}")
    if not ann_csv.is_file():
        raise FileNotFoundError(f"Fehlende Datei: {ann_csv}")

    df = pd.read_csv(ann_csv, sep=",").fillna(-1)

    # Map: {article_id: {figure: [annotation_rows...]}}
    annotations: Dict[str, Dict[str, List[Dict]]] = {}
    for rec in df.to_dict("records"):
        article_id = str(rec["don_article"])
        figure = rec["figure"]
        annotations.setdefault(article_id, {}).setdefault(figure, []).append(rec)

    uid = 0
    for xml_file in sorted(text_dir.iterdir()):
        if not (xml_file.is_file() and xml_file.suffix == ".xml"):
            continue

        collection = bioc.load(str(xml_file))
        for document in collection.documents:
            # Im BioID-Loader wird genau 1 Passage (Figure Caption) erwartet
            assert len(document.passages) == 1, "Mehr als eine Passage in der Caption – unerwartet."
            passage = document.passages[0]
            article_id = document.infons.get("pmc_id", "")
            figure = document.infons.get("sourcedata_figure_dir", "")

            # Annotationen aus CSV anreichern (wie im offiziellen Loader)
            passage_annotations = annotations.get(article_id, {}).get(figure, [])

            # BigBio-KB-Record nachbauen (nur Felder, die wir für Output brauchen)
            text = passage.text or ""
            gold_entities: List[Dict] = []
            for a in passage_annotations:
                # Spaltennamen wie im offiziellen Loader: "first left", "last right", "text", "obj"
                start, end = int(a["first left"]), int(a["last right"])
                label, _normalized = get_entity(str(a["obj"]))
                gold_entities.append({"start": start, "end": end, "label": label})

            # Wir liefern direkt das gewünschte, schlanke Schema
            yield {
                "id": uid if article_id == "" else article_id,  # falls vorhanden, nimm pmc_id
                "text": text,
                "gold_entities": gold_entities,
            }
            uid += 1


def main():
    import argparse
    from tqdm.auto import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bioid-path",
        type=str,
        default=os.environ.get("BIOID_PATH"),
        help="Pfad zu BioIDtraining_2.tar.gz oder Ordner mit 'BioIDtraining_2/' (caption_bioc/*.xml & annotations.csv).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="bioid_bigbio_kb.json",
        help="Name der Ausgabedatei (JSON).",
    )
    args = parser.parse_args()

    if not args.bioid_path:
        raise SystemExit("Bitte --bioid-path angeben oder BIOID_PATH setzen (Tarball oder Ordner).")

    out_path = Path(args.out)
    records = []

    for rec in tqdm(iter_bioid_kb(Path(args.bioid_path)), desc="Exportiere BioID", unit="ex"):
        records.append(rec)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Fertig. Datei geschrieben: {out_path.resolve()}")


if __name__ == "__main__":
    main()
