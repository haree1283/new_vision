# v13 weak-class photo collection (3-4 Dec 2026)

Extra photos for the weak classes (fire, smoke, debris, fallen pole/tree, road blocked/construction).
Every photo was checked by eye before it went into `datasets/23_classes_v13` (copied there, not linked).

| Folder / file | Contents |
|---|---|
| `eye_checked_photos_round_2/` | photos + labels kept after the round-2 eye check; `review/` = the contact sheets that were checked |
| `eye_checked_photos_round_3/` | round 3 (fire, debris, pole); `eye_drops.tsv` = photos dropped by eye |
| `eye_checked_photos_round_*_rejected_list.tsv` | every rejected photo and why (the rejected photos themselves were deleted on 4 Dec) |
| `download_source_lists/` | where photos came from: Roboflow READMEs (licences), web/Wikimedia/YouTube lists, `all_dhash.npy` (hashes used to skip near-duplicates of train photos) |
| `collection_logs/` | console logs of each download / clean run |

The scripts in `../../scripts/` (weak_collect3.py, yt_frames.py, ...) are history: they still use the old folder names
(`final`, `final3`, `fetch`, `rf_raw`, ...).
