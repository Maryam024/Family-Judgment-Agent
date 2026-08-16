# Judgments pending manual download

The two judgments below are already registered in `cases.json` (FAM-011,
FAM-013) with verified, working links to the official Supreme Court of
Pakistan website. Their PDFs could not be added to this folder automatically
because supremecourt.gov.pk blocks automated/bot downloads — they must be
downloaded once, by hand, through a normal browser.

To activate them in the corpus:

1. Open each `source_url` below in a browser and save the PDF.
2. Save it into this folder using the **exact filename** shown (must match
   the `cases.json` key).
3. Delete the corresponding `"note"` field for that entry in `cases.json`
   (optional — cosmetic only).
4. Re-run `python ingest.py` to rebuild the FAISS index.

| Case ID | Title | Save as | Source URL |
|---|---|---|---|
| FAM-011 | Sohail Ahmed v. Mst. Samreena Rasheed Memon and another — Civil Petition No.488-K & 489-K of 2023 (khula / Family Court jurisdiction) | `FAM-011.pdf` | https://www.supremecourt.gov.pk/downloads_judgements/c.p._488_k_2023.pdf |
| FAM-013 | Mohammad Yousaf v. Mst. Huma Saeed — Civil Petition No.2673 of 2022 (dower / interpretation of Nikah Nama) | `FAM-013.pdf` | https://www.supremecourt.gov.pk/downloads_judgements/c.p._2673_2022.pdf |

Additional candidate judgments identified but needing further verification
(exact case numbers / party names / a working PDF link) before they can be
added the same way are listed in the **Judgment Collection Tracker**
spreadsheet supplied alongside this project — see its "New Additions Only"
sheet, status column "Verify before ingest".
