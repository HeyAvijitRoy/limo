"""RQ4(b), LIMO side: index the 589 Gallagher photos with LIMO's own scan_library (4 workers, as the
app does), three times from an empty database, so that LIMO's indexing time and memory can be set
beside Immich's on the same photos and machine. Uses the same process-tree sampler as RQ3.

  python research/ipma/rq4_limo_index.py

Writes results/ipma/rq4/limo_gallagher_index.csv.
"""

import pandas as pd

import common
from rq3_incremental import fresh_db, measured_scan

OUT = common.RESULTS / "rq4"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    library = common.GALLAGHER / "images"
    rows = []
    for trial in range(3):
        db = fresh_db("gallagher_index.db")
        row = {"trial": trial, "photos": len(common.gallagher_images()), "workers": 4,
               **measured_scan(library, db, 4)}
        print(row)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "limo_gallagher_index.csv", index=False)
    common.write_json(OUT / "limo_gallagher_index_run.json", common.run_metadata())


if __name__ == "__main__":
    main()
