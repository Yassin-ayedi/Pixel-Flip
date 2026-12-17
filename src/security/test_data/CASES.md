# Security test cases on real EuroSAT tiles

Built by `generate_eurosat_scenes.py` (pictures: real EuroSAT RGB tiles, enlarged x4 by pixel repetition; the EuroSAT tile behind each generator seed is listed in `sources.json`). Expected values are derived from the layer 1 specification (TSYP14 Security Assessment guide).

| Case | Expected status | Flags (format / signature / metadata / replay) | Reason codes | Description |
|---|---|---|---|---|
| `scenes/01_clean_pass` | PASSED | true / true / true / false | - | Clean PNG signed by sat-alpha-2026a. |
| `scenes/02_clean_pass_bravo_tif` | PASSED | true / true / true / false | - | Clean uncompressed TIFF signed by a second key for its own sensor. |
| `scenes/03_image_tampered` | FAILED | true / false / true / false | HASH_MISMATCH | Image pixels changed after signing; manifest and signature intact. |
| `scenes/04_manifest_tampered` | FAILED | true / false / true / false | SIG_INVALID | Manifest latitude edited after signing. |
| `scenes/05_forged_signature` | FAILED | true / false / true / false | SIG_INVALID | Claims sat-alpha-2026a but signed with the attacker's key. |
| `scenes/06_unknown_key` | FAILED | true / false / true / false | KEY_UNKNOWN | Correctly signed by sat-rogue-99, which is not in the trust store. Sensor exists elsewhere in the store, so metadata is valid. |
| `scenes/07_revoked_key` | FAILED | true / false / true / false | KEY_REVOKED | Mathematically valid signature from the revoked key sat-alpha-2025x. |
| `scenes/08_replay_same_id` | FAILED | true / true / true / true | REPLAY_ID | New picture reusing the already-accepted image_id scene_099. |
| `scenes/09_replay_same_content` | FAILED | true / true / true / true | REPLAY_CONTENT | Fresh image_id, but the bytes of the picture accepted as scene_099. |
| `scenes/10_bad_metadata_review` | REVIEW | true / true / false / false | META_LATITUDE, META_SENSOR | Valid signature; latitude out of range and sensor not allowed for the key. |
| `scenes/11_stale_timestamp_review` | REVIEW | true / true / false / false | META_TIME_STALE | Observation 100 h old (limit 72 h). |
| `scenes/12_fake_format` | FAILED | false / null / null / null | FORMAT_MAGIC | 60-byte text file renamed to .png; manifest and signature consistent with it. |
| `scenes/13_missing_signature` | FAILED | true / false / true / false | SIG_MISSING | Image and manifest present, no .manifest.sig file. |
| `edge_cases/14_empty_file` | FAILED | false / null / null / null | FORMAT_SIZE | Zero-byte .png (below policy.min_file_size_bytes). |
| `edge_cases/15_truncated_png` | FAILED | false / null / null / null | FORMAT_DECODE | PNG cut to 60 % of its length; header parses, full decode fails. |
| `edge_cases/16_disallowed_extension` | FAILED | false / null / null / null | FORMAT_EXTENSION | Valid BMP image; bmp is not in allowed_formats. |
| `edge_cases/17_png_magic_garbage` | FAILED | false / null / null / null | FORMAT_DECODE | Correct PNG magic followed by random bytes; the image library cannot open it. |
| `edge_cases/18_oversized_file` | FAILED | false / null / null / null | FORMAT_SIZE | Normal PNG (several KB) assessed with max_file_size_mb = 0.001 (~1 KB) to avoid a 100 MB fixture. |
| `edge_cases/19_excessive_dimensions` | FAILED | false / null / null / null | FORMAT_DIMENSIONS | Decodable 7000x6000 (42 Mpx) 1-bit PNG, a few KB on disk; limit is 40 Mpx. |
| `edge_cases/20_decompression_bomb_header` | FAILED | false / null / null / null | FORMAT_DIMENSIONS | Tiny PNG whose IHDR claims 100000x100000 px; must be rejected from the header. |
| `edge_cases/21_jpeg_renamed_png` | FAILED | false / null / null / null | FORMAT_MAGIC | Real JPEG saved with a .png extension. |
| `edge_cases/22_malformed_manifest_json` | FAILED | true / false / null / false | MANIFEST_INVALID | Truncated, unparseable manifest JSON. No manifest object, so metadata cannot run (null). |
| `edge_cases/23_manifest_missing_field` | FAILED | true / false / true / false | MANIFEST_INVALID | Validly signed manifest without the required 'nonce' field. |
| `edge_cases/24_manifest_bad_version` | FAILED | true / false / true / false | MANIFEST_INVALID | Validly signed manifest with manifest_version 2. |
| `edge_cases/25_manifest_duplicate_keys` | FAILED | true / false / null / false | MANIFEST_INVALID | Manifest text repeats the image_id key with two values; ambiguous, so rejected. |
| `edge_cases/26_missing_manifest_file` | FAILED | true / false / null / false | MANIFEST_INVALID | No manifest file at all. |
| `edge_cases/27_invalid_base64_signature` | FAILED | true / false / true / false | SIG_INVALID | .sig file exists but is not valid base64. |
| `edge_cases/28_signature_wrong_length` | FAILED | true / false / true / false | SIG_INVALID | Valid base64 but only 32 bytes (an Ed25519 signature is 64). |
| `edge_cases/29_key_expired` | FAILED | true / false / true / false | KEY_NOT_VALID | Active key valid 2024-01-01..2025-01-01 used to sign on 2026-10-13. |
| `edge_cases/30_key_not_yet_valid` | FAILED | true / false / true / false | KEY_NOT_VALID | Active key valid from 2027-01-01 used to sign on 2026-10-13. |
| `edge_cases/31_signed_at_unparseable` | FAILED | true / false / true / false | KEY_NOT_VALID | signed_at is not ISO-8601, so it cannot be shown to lie in the key's validity period. |
| `edge_cases/32_metadata_missing_timestamp` | REVIEW | true / true / false / false | META_MISSING_FIELD | Validly signed manifest whose metadata lacks 'timestamp'. |
| `edge_cases/33_invalid_longitude` | REVIEW | true / true / false / false | META_LONGITUDE | Longitude 200.5 (range is +-180). |
| `edge_cases/34_non_numeric_latitude` | REVIEW | true / true / false / false | META_LATITUDE | Latitude given as the string "36.8" instead of a number. |
| `edge_cases/35_future_timestamp` | REVIEW | true / true / false / false | META_TIME_FUTURE | Observation 1 h after the reference time (skew tolerance 300 s). |
| `edge_cases/36_timestamp_within_clock_skew` | PASSED | true / true / true / false | - | Observation 4 min after the reference time; inside the 300 s skew, so accepted. |
| `edge_cases/37_invalid_timestamp_format` | REVIEW | true / true / false / false | META_TIME_INVALID | Timestamp uses a space and no 'Z'. |
| `edge_cases/38_filename_mismatch` | REVIEW | true / true / false / false | META_FILENAME | Manifest names scene_038_original.png; the received file is scene_038.png. |
| `edge_cases/39_sensor_of_other_key` | REVIEW | true / true / false / false | META_SENSOR | sat-alpha-2026a signs for SAT-BRAVO-01, which only the bravo key may speak for. |
| `edge_cases/40_all_metadata_checks_fail` | REVIEW | true / true / false / false | META_LATITUDE, META_LONGITUDE, META_SENSOR, META_TIME_STALE | Several metadata failures at once; codes must follow guide 4.3 order. |
| `edge_cases/41_unknown_key_unknown_sensor` | FAILED | true / false / false / false | KEY_UNKNOWN, META_SENSOR | Unknown key and a sensor that exists nowhere in the trust store. |
| `edge_cases/42_tampered_manifest_bad_latitude` | FAILED | true / false / false / false | SIG_INVALID, META_LATITUDE | Manifest edited after signing to an invalid latitude: FAILED dominates REVIEW. |
| `edge_cases/43_replay_id_and_content` | FAILED | true / true / true / true | REPLAY_ID, REPLAY_CONTENT | Exact resend of the accepted scene_099 (same ID and same bytes). |
| `edge_cases/44_metadata_policy_failed` | FAILED | true / true / false / false | META_TIME_STALE | Stale observation under a policy whose metadata_failure_action is FAILED. |
| `edge_cases/45_clean_jpeg_pass` | PASSED | true / true / true / false | - | Clean JPEG with the .jpeg spelling (treated as jpg). |
| `edge_cases/46_missing_image_file` | FAILED | false / null / null / null | FORMAT_MISSING | Manifest and signature present, image file absent. |
| `edge_cases/47_non_ascii_manifest_utf8` | PASSED | true / true / true / false | - | Signed manifest with non-ASCII text in an extra metadata field, stored on disk as raw UTF-8. Verification must re-canonicalise with ensure_ascii=False. |
| `edge_cases/48_non_ascii_manifest_escaped` | PASSED | true / true / true / false | - | Signed manifest with non-ASCII text in an extra metadata field, stored on disk as \u escapes. Verification must re-canonicalise with ensure_ascii=False. |
