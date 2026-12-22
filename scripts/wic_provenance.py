#!/usr/bin/env python3
"""Shared WIC GISAID provenance, passage-classification, and XLS metadata helpers."""

from __future__ import annotations

import glob
import hashlib
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Mapping

from wic_name_utils import canonical_strain, normalize_key

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Manually verified 1-to-1 geographic spelling aliases confirmed in the local
# GISAID EpiFlu metadata spreadsheets (Item 08).
VERIFIED_LOCATION_ALIASES: dict[str, list[str]] = {
    "ATHENS": ["ATHENSGR"],
    "DNIPROPETROVSK": ["DNIPRO"],
    "STPETERSBURG": ["SAINTPETERSBURG"],
    "KAZAKHSTAN": ["KAZAKSTAN"],
}

FREESECT = 0xFFFFFFFF
ENDOFCHAIN = 0xFFFFFFFE
FATSECT = 0xFFFFFFFD
DIFSECT = 0xFFFFFFFC


def sequence_sha256(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def sequence_short_hash(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8")).hexdigest()[:16]


def parse_strain_parts(strain: str) -> tuple[str, str, str] | None:
    """Parse A/<location>/<number>/<year> into (LOC_ALNUM, NUM_NORM, YEAR4)."""
    c = canonical_strain(strain)
    parts = [p for p in c.split("/") if p]
    if len(parts) < 4 or parts[0] not in {"A", "B"}:
        return None
    yr = parts[-1]
    if not re.fullmatch(r"\d{2}|\d{4}", yr):
        return None
    if len(yr) == 2:
        y_int = int(yr)
        yr = f"19{yr}" if y_int >= 60 else f"20{yr}"
    num = parts[-2]
    loc = re.sub(r"[^A-Z0-9]", "", "".join(parts[1:-2]))
    num_norm = re.sub(r"[^A-Z0-9]", "", num)
    if num_norm.isdigit():
        num_norm = str(int(num_norm))
    return loc, num_norm, yr


def alias_keys_for_strain(strain: str) -> list[str]:
    """Return exact normalized key plus verified 1-to-1 geographic/year alias keys."""
    base_k = normalize_key(strain)
    keys = [base_k]
    parsed = parse_strain_parts(strain)
    if parsed:
        loc, num, yr = parsed
        yr2 = yr[2:]
        k_yr2 = f"A{loc}{num}{yr2}"
        if k_yr2 not in keys:
            keys.append(k_yr2)
        for alt_loc in VERIFIED_LOCATION_ALIASES.get(loc, []):
            for y in (yr, yr2):
                ak = f"A{alt_loc}{num}{y}"
                if ak not in keys:
                    keys.append(ak)
    return keys


def parse_gisaid_header(header: str) -> dict[str, str]:
    """Parse pipe-delimited GISAID protein FASTA headers (WIC 6-field or H3N2 style)."""
    parts = header.split("|")
    epi_matches = re.findall(r"EPI_ISL_\d+", header.upper())
    epi_id = epi_matches[0] if epi_matches else ""

    if len(parts) >= 2 and parts[0].strip().upper().startswith("EPI_ISL_"):
        padded = parts + [""] * max(0, 6 - len(parts))
        return {
            "isolate_id": padded[0].strip().upper(),
            "header_strain": padded[1].replace("_", "/").strip(),
            "header_collection_date": padded[2].strip(),
            "header_passage": padded[3].strip(),
            "header_submission_date": padded[4].strip(),
            "header_lab": padded[5].strip(),
            "header_raw": header,
        }

    # H3N2/gisaid_sequences.fasta format: Strain|...|EPI_ISL_...
    strain_part = parts[0].replace("_", "/").strip() if parts else header
    return {
        "isolate_id": epi_id or parts[0].strip(),
        "header_strain": strain_part,
        "header_collection_date": "",
        "header_passage": "",
        "header_submission_date": "",
        "header_lab": "",
        "header_raw": header,
    }


def classify_source_passage(passage: str) -> tuple[str, str]:
    """Conservative source-sequence passage classifier (Item 08).

    Returns (passage_class, detail) where passage_class is one of:
      - 'original': direct clinical specimen / unpassaged sequence
      - 'cell': documented cell-line passage without egg or ambiguous prior host
      - 'cell_ambiguous_prior': cell tokens with unspecified prior host (e.g., P1/SIAT1, xMDCK1, X/C1, ?/SIAT1, MIX)
      - 'egg': egg-passaged
      - 'mixed': both egg and cell tokens
      - 'unknown': blank or unrecognized
    """
    raw = str(passage or "").strip()
    if not raw or raw in {".", "-", "?", "UNKNOWN", "Unknown", "unknown", "NA", "N/A", "X"}:
        return "unknown", "blank_or_unknown"

    u = raw.upper().replace("_", " ").strip()
    u_norm = re.sub(r"\s+", " ", u)

    has_egg = (
        any(tok in u_norm for tok in ["EGG", "ALLANTO", "AMNIO", "EMBRYO", "SPF", "CHICK"])
        or bool(re.search(r"(^|[^A-Z])E\d", u_norm))
        or bool(re.search(r"(^|[/+,; ])EX($|[/+,; ])", u_norm))
        or bool(re.search(r"(^|[/+,; ])X?E\d", u_norm))
        or bool(re.search(r"(^|[/+,; ])CE\d", u_norm))
        or bool(re.search(r"(^|[/+,; ])ECE\d", u_norm))
        or bool(re.search(r"NC\d*E\d", u_norm))
    )

    has_orig_tok = (
        any(
            tok in u_norm
            for tok in [
                "ORIGINAL",
                "DIRECT",
                "CLINICAL",
                "SPECIMEN",
                "SWAB",
                "UNPASSAGED",
                "ASPIRATE",
                "WASH",
                "THROAT",
                "NASAL",
                "NASOPHARYNGEAL",
                "SPUTUM",
                "OROPHARYNGEAL",
                "PRIMARY SPECIMEN",
                "PATIENT",
                "NO PASSAGE",
                "NON-PASSAGED",
            ]
        )
        or bool(re.fullmatch(r"C\.?S\.?", u_norm))
        or bool(re.fullmatch(r"ORI(G)?\.?", u_norm))
        or bool(re.search(r"(^|[/+,;= ])CS($|[/+,;= ])", u_norm))
    )

    has_cell_tok = (
        any(
            tok in u_norm
            for tok in [
                "SIAT",
                "MDCK",
                "CELL",
                "CACO",
                "HCK",
                "VERO",
                "LLC-MK",
                "LLCMK",
                "RMK",
                "PMK",
                "QMC",
                "MK1",
                "MK2",
                "MK3",
                "MKX",
                "RHMK",
                "TISSUE",
                "TC",
                "AX4",
                "A549",
                "HELA",
                "MRC5",
                "BHK",
                "MDC",
                "SIA",
            ]
        )
        or bool(re.search(r"(^|[/+,;= -])C\s*\d", u_norm))
        or bool(re.search(r"(^|[/+,;= -])CX($|[/+,;= (\-0-9])", u_norm))
        or bool(re.search(r"(^|[/+,;= -])S\d", u_norm))
        or bool(re.search(r"(^|[/+,;= -])M\d", u_norm))
        or bool(re.search(r"(^|[/+,;= -])CL[ ,/+]", u_norm))
    )

    # Benign "<CELL_LINE> X" means unspecified passage count inside a named cell line.
    u_for_ambig = re.sub(r"\b(MDCK|SIAT|CELL|QMC|VERO)\s+X\b", r"\1X", u_norm)

    has_ambig_prior = (
        "?" in u_for_ambig
        or "UNKNOWN" in u_for_ambig
        or "UNSPECIFIED" in u_for_ambig
        or "MIX" in u_for_ambig
        or bool(re.search(r"(^|[/+,; ])X\d*(?=[/,+; ]|$)", u_for_ambig))
        or bool(re.search(r"(^|[/+,; ])X(?:MDCK|SIAT|C\d|S\d|M\d)", u_for_ambig))
        or bool(re.search(r"(^|[/+,; ])P\d+[/+,; ]", u_for_ambig))
        or bool(re.search(r"(^|[/+,; ])PASSAGE\s*\d", u_for_ambig))
    )

    if has_egg and has_cell_tok:
        return "mixed", "egg_and_cell"
    if has_egg:
        return "egg", "egg_token"

    if has_orig_tok and has_cell_tok:
        if has_ambig_prior:
            return "cell_ambiguous_prior", "cell_orig_ambig"
        return "cell", "cell_from_orig"

    if has_cell_tok and re.search(r"-ORI($|[^A-Z])", u_norm):
        if has_ambig_prior:
            return "cell_ambiguous_prior", "cell_ori_ambig"
        return "cell", "cell_dash_ori"

    if has_orig_tok and not has_cell_tok:
        if has_ambig_prior:
            return "unknown", "orig_with_ambig"
        return "original", "original_specimen"

    if has_cell_tok and not has_orig_tok:
        if has_ambig_prior:
            return "cell_ambiguous_prior", "cell_ambig_prior"
        return "cell", "pure_cell"

    return "unknown", "unrecognized"


def passage_rank_score(passage_class: str) -> int:
    return {
        "original": 0,
        "cell": 1,
        "cell_ambiguous_prior": 2,
        "unknown": 3,
        "egg": 4,
        "mixed": 5,
    }.get(passage_class, 6)


def passage_burden(passage: str) -> int:
    digits = [int(x) for x in re.findall(r"\d+", str(passage or ""))]
    return sum(digits) if digits else 0


# ---------------------------------------------------------------------------
# Pure-Python OLE2 + BIFF8 (.xls) reader for GISAID EpiFlu metadata exports
# ---------------------------------------------------------------------------


def _extract_ole_stream(path: Path, target_names: tuple[str, ...] = ("Workbook", "Book")) -> bytes:
    data = path.read_bytes()
    if data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError(f"{path} is not an OLE2 file")

    sector_shift, _ = struct.unpack_from("<HH", data, 30)
    sector_size = 1 << sector_shift
    num_fat_sectors = struct.unpack_from("<I", data, 44)[0]
    first_dir_sector = struct.unpack_from("<I", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]
    first_difat_sector = struct.unpack_from("<I", data, 68)[0]
    num_difat_sectors = struct.unpack_from("<I", data, 72)[0]

    def read_sector(sid: int) -> bytes:
        offset = (sid + 1) * sector_size
        return data[offset : offset + sector_size]

    fat_sids: list[int] = [sid for sid in struct.unpack_from("<109I", data, 76) if sid != FREESECT]
    difat_sid = first_difat_sector
    entries_per_difat = (sector_size // 4) - 1
    for _ in range(num_difat_sectors):
        if difat_sid in (FREESECT, ENDOFCHAIN):
            break
        vals = struct.unpack(f"<{sector_size // 4}I", read_sector(difat_sid))
        fat_sids.extend(sid for sid in vals[:entries_per_difat] if sid != FREESECT)
        difat_sid = vals[-1]

    if len(fat_sids) < num_fat_sectors:
        raise ValueError(f"Expected {num_fat_sectors} FAT sectors, got {len(fat_sids)}")

    fat: list[int] = []
    n_per_sec = sector_size // 4
    for sid in fat_sids[:num_fat_sectors]:
        fat.extend(struct.unpack(f"<{n_per_sec}I", read_sector(sid)))

    def read_chain(start_sid: int, expected_size: int | None = None) -> bytes:
        chunks = []
        sid = start_sid
        seen = 0
        max_steps = len(fat) + 1
        while sid not in (ENDOFCHAIN, FREESECT):
            chunks.append(read_sector(sid))
            sid = fat[sid]
            seen += 1
            if seen > max_steps:
                raise RuntimeError("FAT cycle detected")
        raw = b"".join(chunks)
        return raw[:expected_size] if expected_size is not None else raw

    dir_bytes = read_chain(first_dir_sector)
    for off in range(0, len(dir_bytes), 128):
        entry = dir_bytes[off : off + 128]
        if len(entry) < 128:
            break
        name_len = struct.unpack_from("<H", entry, 64)[0]
        if name_len < 2 or name_len > 64:
            continue
        name = entry[: name_len - 2].decode("utf-16le", errors="replace")
        obj_type = entry[66]
        if obj_type == 2 and name in target_names:
            start_sid = struct.unpack_from("<I", entry, 116)[0]
            stream_size = struct.unpack_from("<Q", entry, 120)[0]
            if sector_size == 512:
                stream_size &= 0xFFFFFFFF
            if stream_size < mini_cutoff:
                raise NotImplementedError("Mini-stream Workbook not supported")
            return read_chain(start_sid, stream_size)

    raise ValueError(f"Could not find Workbook stream in {path}")


class _SpanReader:
    def __init__(self, payloads: list[bytes]):
        self.payloads = payloads
        self.rec_idx = 0
        self.pos = 0

    def _ensure(self) -> None:
        while self.rec_idx < len(self.payloads) and self.pos >= len(self.payloads[self.rec_idx]):
            self.rec_idx += 1
            self.pos = 0

    def read_raw(self, n: int) -> bytes:
        out = bytearray()
        rem = n
        while rem > 0:
            self._ensure()
            buf = self.payloads[self.rec_idx]
            take = min(rem, len(buf) - self.pos)
            out.extend(buf[self.pos : self.pos + take])
            self.pos += take
            rem -= take
        return bytes(out)

    def read_xl_unicode_string(self) -> str:
        cch = struct.unpack("<H", self.read_raw(2))[0]
        flags = self.read_raw(1)[0]
        is_utf16 = bool(flags & 0x01)
        has_ext = bool(flags & 0x04)
        has_rich = bool(flags & 0x08)
        c_run = struct.unpack("<H", self.read_raw(2))[0] if has_rich else 0
        cb_ext = struct.unpack("<I", self.read_raw(4))[0] if has_ext else 0

        parts: list[str] = []
        chars_left = cch
        while chars_left > 0:
            if self.pos >= len(self.payloads[self.rec_idx]):
                self.rec_idx += 1
                self.pos = 0
                cont_flag = self.payloads[self.rec_idx][0]
                self.pos = 1
                is_utf16 = bool(cont_flag & 0x01)
            buf = self.payloads[self.rec_idx]
            bpc = 2 if is_utf16 else 1
            take_chars = min(chars_left, (len(buf) - self.pos) // bpc)
            take_bytes = take_chars * bpc
            chunk = buf[self.pos : self.pos + take_bytes]
            self.pos += take_bytes
            parts.append(chunk.decode("utf-16le") if is_utf16 else chunk.decode("latin1"))
            chars_left -= take_chars

        skip = c_run * 4 + cb_ext
        if skip:
            self.read_raw(skip)
        return "".join(parts)


def _decode_rk(rk: int) -> float | int:
    is_div100 = bool(rk & 0x01)
    is_int = bool(rk & 0x02)
    if is_int:
        val = struct.unpack("<i", struct.pack("<I", rk))[0] >> 2
        return val / 100.0 if is_div100 else val
    val = struct.unpack("<d", struct.pack("<II", 0, rk & 0xFFFFFFFC))[0]
    return val / 100.0 if is_div100 else val


def _parse_biff8_string_at(payload: bytes, offset: int) -> str:
    cch = struct.unpack_from("<H", payload, offset)[0]
    flags = payload[offset + 2]
    is_utf16 = bool(flags & 0x01)
    has_ext = bool(flags & 0x04)
    has_rich = bool(flags & 0x08)
    pos = offset + 3 + (2 if has_rich else 0) + (4 if has_ext else 0)
    nbytes = cch * (2 if is_utf16 else 1)
    chunk = payload[pos : pos + nbytes]
    return chunk.decode("utf-16le") if is_utf16 else chunk.decode("latin1")


def read_xls_sheet_rows(path: Path, sheet_name: str | None = None) -> tuple[list[str], list[dict[str, str]]]:
    wb = _extract_ole_stream(path)
    n = len(wb)
    pos = 0
    sheets: list[tuple[str, int]] = []
    sst: list[str] = []

    while pos + 4 <= n:
        opcode, length = struct.unpack_from("<HH", wb, pos)
        payload = wb[pos + 4 : pos + 4 + length]
        pos += 4 + length
        if opcode == 0x000A:
            break
        if opcode == 0x0085:
            bof_off = struct.unpack_from("<I", payload, 0)[0]
            name_len = payload[6]
            flags = payload[7]
            if flags & 0x01:
                sname = payload[8 : 8 + name_len * 2].decode("utf-16le")
            else:
                sname = payload[8 : 8 + name_len].decode("latin1")
            sheets.append((sname, bof_off))
        elif opcode == 0x00FC:
            sst_payloads = [payload]
            while pos + 4 <= n:
                nxt_op, nxt_len = struct.unpack_from("<HH", wb, pos)
                if nxt_op != 0x003C:
                    break
                sst_payloads.append(wb[pos + 4 : pos + 4 + nxt_len])
                pos += 4 + nxt_len
            reader = _SpanReader(sst_payloads)
            _, unique_strings = struct.unpack("<II", reader.read_raw(8))
            sst = [reader.read_xl_unicode_string() for _ in range(unique_strings)]

    if not sheets:
        raise ValueError(f"No sheets found in {path}")
    target_off = sheets[0][1] if sheet_name is None else next((off for nm, off in sheets if nm == sheet_name), None)
    if target_off is None:
        raise ValueError(f"Sheet {sheet_name!r} not found in {path}")

    pos = target_off
    rows_by_idx: dict[int, dict[int, str]] = {}
    max_col = 0
    last_formula_rc: tuple[int, int] | None = None

    while pos + 4 <= n:
        opcode, length = struct.unpack_from("<HH", wb, pos)
        payload = wb[pos + 4 : pos + 4 + length]
        pos += 4 + length
        if opcode == 0x000A:
            break
        if opcode == 0x00FD:  # LABELSST
            r, c, _, sst_idx = struct.unpack_from("<HHHI", payload, 0)
            rows_by_idx.setdefault(r, {})[c] = sst[sst_idx] if sst_idx < len(sst) else ""
            max_col = max(max_col, c)
        elif opcode == 0x0204:  # LABEL
            r, c = struct.unpack_from("<HH", payload, 0)
            rows_by_idx.setdefault(r, {})[c] = _parse_biff8_string_at(payload, 6)
            max_col = max(max_col, c)
        elif opcode == 0x0203:  # NUMBER
            r, c = struct.unpack_from("<HH", payload, 0)
            val = struct.unpack_from("<d", payload, 6)[0]
            rows_by_idx.setdefault(r, {})[c] = str(int(val)) if val == int(val) else str(val)
            max_col = max(max_col, c)
        elif opcode == 0x027E:  # RK
            r, c = struct.unpack_from("<HH", payload, 0)
            val = _decode_rk(struct.unpack_from("<I", payload, 6)[0])
            rows_by_idx.setdefault(r, {})[c] = str(val)
            max_col = max(max_col, c)
        elif opcode == 0x00BD:  # MULRK
            r, c_first = struct.unpack_from("<HH", payload, 0)
            c_last = struct.unpack_from("<H", payload, length - 2)[0]
            off = 4
            row_dict = rows_by_idx.setdefault(r, {})
            for c in range(c_first, c_last + 1):
                val = _decode_rk(struct.unpack_from("<I", payload, off + 2)[0])
                row_dict[c] = str(val)
                off += 6
            max_col = max(max_col, c_last)
        elif opcode == 0x0006:  # FORMULA
            r, c = struct.unpack_from("<HH", payload, 0)
            res = payload[6:14]
            if res[6] == 0xFF and res[7] == 0xFF and res[0] == 0x00:
                last_formula_rc = (r, c)
            else:
                val = struct.unpack("<d", res)[0]
                rows_by_idx.setdefault(r, {})[c] = str(int(val)) if val == int(val) else str(val)
                last_formula_rc = None
            max_col = max(max_col, c)
        elif opcode == 0x0207 and last_formula_rc is not None:  # STRING
            r, c = last_formula_rc
            rows_by_idx.setdefault(r, {})[c] = _parse_biff8_string_at(payload, 0)
            last_formula_rc = None

    if not rows_by_idx:
        return [], []
    header_row_idx = min(rows_by_idx)
    header_cells = rows_by_idx[header_row_idx]
    headers = [header_cells.get(c, f"col_{c}").strip() for c in range(max_col + 1)]
    out_rows: list[dict[str, str]] = []
    for r in sorted(rows_by_idx):
        if r == header_row_idx:
            continue
        cells = rows_by_idx[r]
        out_rows.append({headers[c]: cells.get(c, "") for c in range(len(headers))})
    return headers, out_rows


def load_gisaid_xls_metadata(
    xls_glob: str = "H3N2-WIC/data/raw/gisaid/gisaid_meta_*.xls",
) -> tuple[dict[str, dict[str, str]], dict[str, list[dict[str, str]]]]:
    """Load isolate metadata from all matching GISAID EpiFlu .xls exports."""
    by_id: dict[str, dict[str, str]] = {}
    by_key: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path_str in sorted(glob.glob(xls_glob)):
        _, recs = read_xls_sheet_rows(Path(path_str))
        fname = Path(path_str).name
        for r in recs:
            iid = r.get("Isolate_Id", "").strip().upper()
            iname = r.get("Isolate_Name", "").strip()
            if not iid or not iname:
                continue
            passage = r.get("Passage_History", "").strip()
            p_cls, p_det = classify_source_passage(passage)
            rec = {
                "Isolate_Id": iid,
                "Isolate_Name": iname,
                "Passage_History": passage,
                "source_passage_class": p_cls,
                "source_passage_detail": p_det,
                "Collection_Date": r.get("Collection_Date", "").strip(),
                "Location": r.get("Location", "").strip(),
                "Host": r.get("Host", "").strip(),
                "Isolate_Submitter": r.get("Isolate_Submitter", "").strip(),
                "metadata_file": fname,
                "norm_key": normalize_key(iname),
            }
            by_id[iid] = rec
            by_key[rec["norm_key"]].append(rec)
    return by_id, by_key


def read_fasta_records_full(path: str | Path) -> list[tuple[str, str]]:
    """Read FASTA preserving full headers (never splitting on whitespace)."""
    records: list[tuple[str, str]] = []
    current_header: str | None = None
    chunks: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    seq = "".join(chunks).upper().replace("*", "").replace(" ", "")
                    records.append((current_header, seq))
                current_header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
    if current_header is not None:
        seq = "".join(chunks).upper().replace("*", "").replace(" ", "")
        records.append((current_header, seq))
    return records


def load_combined_gisaid_pool(
    fasta_paths: Mapping[str, str | Path],
    xls_by_id: Mapping[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, object]]:
    """Build a unified EPI_ISL -> verified sequence + metadata pool across immutable local FASTAs.

    Priority order follows the insertion order of `fasta_paths`. When the same
    EPI_ISL appears multiple times in a FASTA, prefer the longest, lowest-ambiguity
    HA sequence. Header passage takes precedence when present, falling back to
    XLS `Passage_History`.
    """
    xls_by_id = xls_by_id or {}
    pool: dict[str, dict[str, object]] = {}

    for source_tag, path_like in fasta_paths.items():
        path = Path(path_like)
        if not path.exists():
            raise FileNotFoundError(f"Required GISAID FASTA not found: {path}")
        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for header, seq in read_fasta_records_full(path):
            if not seq:
                continue
            meta = parse_gisaid_header(header)
            iid = meta["isolate_id"]
            if not iid.startswith("EPI_ISL_"):
                continue
            meta["sequence"] = seq
            meta["sequence_length"] = len(seq)
            meta["ambiguity_count"] = sum(1 for c in seq if c not in STANDARD_AA)
            meta["sequence_sha256"] = sequence_sha256(seq)
            meta["sequence_hash"] = sequence_short_hash(seq)
            meta["source_fasta_tag"] = source_tag
            meta["source_fasta_path"] = str(path)
            grouped[iid].append(meta)

        for iid, candidates in grouped.items():
            if iid in pool:
                continue
            best = sorted(
                candidates,
                key=lambda m: (-int(m["sequence_length"]), int(m["ambiguity_count"]), str(m["header_raw"])),
            )[0]
            xls_row = xls_by_id.get(iid, {})
            raw_passage = str(best["header_passage"]).strip() or str(xls_row.get("Passage_History", "")).strip()
            p_cls, p_det = classify_source_passage(raw_passage)
            best["source_passage_raw"] = raw_passage
            best["source_passage_class"] = p_cls
            best["source_passage_detail"] = p_det
            best["source_passage_score"] = passage_rank_score(p_cls)
            best["source_passage_burden"] = passage_burden(raw_passage)
            best["xls_isolate_name"] = str(xls_row.get("Isolate_Name", ""))
            best["xls_collection_date"] = str(xls_row.get("Collection_Date", "")) or str(best["header_collection_date"])
            best["xls_location"] = str(xls_row.get("Location", ""))
            best["xls_host"] = str(xls_row.get("Host", ""))
            best["xls_metadata_file"] = str(xls_row.get("metadata_file", ""))
            pool[iid] = best

    return pool
