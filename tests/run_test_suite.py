"""Run the classifier on test products and append results to JSONL.

Run:   python -m tests.run_test_suite
Appends to: tests/test_results.jsonl  (one JSON row per test run)
"""

import json
import pickle
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import structlog

from src.classifier import classify_product_top3
from src.config import ANTHROPIC_MODEL, GRAPH_PATH

# ── Quieter logging during test runs ─────────────────────────────
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(20),  # WARNING+ only
)

JSONL_PATH = Path("tests/test_results.jsonl")

# Timezone: CET/CEST (UTC+1 winter time)
TZ_CET = timezone(timedelta(hours=1))

# ── Test products ─────────────────────────────────────────────────
TEST_PRODUCTS = [
    {
        "description": "Rostfria stålskruvar M6x30 – rostfria maskinskruvar med sexkanthuvud, förpackning à 200 st",
        "expected_chapter": "73",
        "expected_hs4": "7318",
    },
    {
        "description": "Ekologisk arabicakaffe, hela bönor – rostade kaffebönor, arabica, 1 kg förpackning i papper",
        "expected_chapter": "09",
        "expected_hs4": "0901",
    },
    {
        "description": "Damhandväska i konstläder – svart handväska med axelrem, syntetiskt läder, dragkedja",
        "expected_chapter": "42",
        "expected_hs4": "4202",
    },
    {
        "description": "LED-lampa E27 9W – varmvitt LED-ljus, 806 lumen, dimbar, energiklass A++",
        "expected_chapter": "85",
        "expected_hs4": "8539",
    },
    {
        "description": "Fryst laxfilé – norsk odlad atlantlax, skin-on, portionsbitar ca 150 g, fryst",
        "expected_chapter": "03",
        "expected_hs4": "0304",
    },
    {
        "description": "Bomullst-shirt herr – vit rundhalsad t-shirt, 100% bomull, storlek M",
        "expected_chapter": "61",
        "expected_hs4": "6109",
    },
    {
        "description": "Trådlös Bluetooth-mus – optisk mus, svart, med USB-dongle och AA-batteri",
        "expected_chapter": "84",
        "expected_hs4": "8471",
    },
    {
        "description": "Keramisk kopp med lock – 350 ml vit keramikmugg med silikonlock, för te/kaffe",
        "expected_chapter": "69",
        "expected_hs4": "6912",
    },
    {
        "description": "Solglasögon polariserade – sportmodell, svarta bågar, kategori 3-linser",
        "expected_chapter": "90",
        "expected_hs4": "9004",
    },
    {
        "description": "Barncykel 16 tum – rosa flickcykel med stödhjul, stålram, fotbroms",
        "expected_chapter": "87",
        "expected_hs4": "8712",
    },
    {
        "description": "Olivolja extra virgin – kallpressad olivolja, 500 ml glasflaska, italienskt ursprung",
        "expected_chapter": "15",
        "expected_hs4": "1509",
    },
    {
        "description": "Trädgårdsbeskärare – sekatör med bypass-blad, aluminiumhandtag, längd 20 cm",
        "expected_chapter": "82",
        "expected_hs4": "8201",
    },
    {
        "description": "Hundmat torrfoder – kyckling & ris, för vuxna hundar, 12 kg säck",
        "expected_chapter": "23",
        "expected_hs4": "2309",
    },
    {
        "description": "Bärbar powerbank 10000 mAh – svart, med dubbla USB-utgångar och USB-C",
        "expected_chapter": "85",
        "expected_hs4": "8507",
    },
    {
        "description": "Porslinstallrik djup – vit tallrik Ø 22 cm, mikrovågs- och diskmaskinssäker",
        "expected_chapter": "69",
        "expected_hs4": "6911",
    },
    {
        "description": "Duschdraperi – 180×200 cm, vit plast med krokringar",
        "expected_chapter": "39",
        "expected_hs4": "3924",
    },
    {
        "description": "LED-strip 5 meter – RGB, självhäftande, med fjärrkontroll, 12V",
        "expected_chapter": "85",
        "expected_hs4": "8539",
    },
    {
        "description": "Järnfilé – fryst nötfilé, ca 300 g portionsbitar, vakuumförpackad",
        "expected_chapter": "02",
        "expected_hs4": "0202",
    },
    {
        "description": "Läppstift matt – rött, cruelty-free, 4 g i plastfodral",
        "expected_chapter": "33",
        "expected_hs4": "3304",
    },
    {
        "description": "Träleksak stapeltorn – 10 bitar färgade träkuber, för barn 1–3 år",
        "expected_chapter": "95",
        "expected_hs4": "9503",
    },
    {
        "description": "Solcellsdrivet trädgårdsljus – LED-lampa med inbyggd solpanel och rörelsesensor, stake i plast, höjd 40 cm",
        "expected_chapter": "85",
        "expected_hs4": "8543",
    },
    {
        "description": "Silikonform för muffins – 12 muffinsformar i flexibel silikon, blå färg, ugnssäker upp till 230 °C",
        "expected_chapter": "39",
        "expected_hs4": "3924",
    },
    {
        "description": "Elektrisk tandborste barn – uppladdningsbar sonisk tandborste med timersignal, mjuk borste, rosa Disney-motiv",
        "expected_chapter": "85",
        "expected_hs4": "8509",
    },
    {
        "description": "Gummistövlar unisex – svarta klassiska gummistövlar med förstärkt tå, storlek 42, fodrade",
        "expected_chapter": "64",
        "expected_hs4": "6401",
    },
    {
        "description": "Kemiskt färgämne för textil – pulverfärg svart, 500 g burk, för bomull och viskos, hemmabruk",
        "expected_chapter": "32",
        "expected_hs4": "3204",
    },
]


def run_tests(only_from: int | None = None) -> None:
    """Run test products through the classifier and append results to JSONL.

    Each test classifies a product using classify_product_top3, compares
    the result's chapter and HS4 against expected values, and writes a
    full traceability record (prompts, responses, path, confidence) to
    tests/test_results.jsonl. Supports --from=N to resume from a specific test.

    Args:
        only_from: If set, run only products with index >= only_from (1-based).
    """
    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)
    products = TEST_PRODUCTS
    if only_from is not None:
        products = TEST_PRODUCTS[only_from - 1:]
    print(f"Graph loaded: {G.number_of_nodes()} nodes")
    print(f"Running {len(products)} tests...\n")

    correct_chapter = 0
    correct_hs4 = 0
    total_cost = 0.0
    total_calls = 0
    total_time = 0.0
    new_rows: list[dict] = []

    run_ts = datetime.now(tz=TZ_CET).isoformat(timespec="seconds")

    start_idx = only_from if only_from is not None else 1
    for i, test in enumerate(products, start_idx):
        desc = test["description"]
        print(f"[{i:2d}/{len(TEST_PRODUCTS)}] {desc[:60]}...", end=" ", flush=True)

        start = time.time()
        results = classify_product_top3(G, desc)
        result = results[0]  # Best (highest confidence) result
        elapsed = time.time() - start

        total_cost += result.estimated_cost_usd
        total_calls += result.api_calls
        total_time += elapsed

        # Extract chapter and HS4 from the path
        actual_chapter = ""
        actual_hs4 = ""
        for step in result.path:
            node_data = G.nodes.get(step.chosen.code, {})
            level = node_data.get("level", -1)
            if level == 2:
                actual_chapter = step.chosen.code
            elif level == 3:
                actual_hs4 = step.chosen.code

        chapter_ok = actual_chapter == test["expected_chapter"]
        hs4_ok = actual_hs4 == test["expected_hs4"]
        if chapter_ok:
            correct_chapter += 1
        if hs4_ok:
            correct_hs4 += 1

        # Get metadata from the final node
        final_node = G.nodes.get(result.final_code, {})
        duty_display = final_node.get("duty_display", "") or "—"

        # Confidence per step
        confidences = [step.chosen.confidence for step in result.path]
        conf_str = "/".join(confidences)

        status = "OK" if chapter_ok and hs4_ok else ("~" if chapter_ok else "FAIL")
        print(
            f"{result.final_code} [{status}] "
            f"duty={duty_display:>6s} "
            f"conf={conf_str} "
            f"${result.estimated_cost_usd:.3f} {elapsed:.0f}s"
        )
        if len(results) > 1:
            alt_codes = ", ".join(r.final_code for r in results[1:])
            print(f"         alt: {alt_codes}")

        # Serialize full traceability for each top-3 candidate
        top3_details = []
        for rank, r in enumerate(results, 1):
            candidate = {
                "rank": rank,
                "final_code": r.final_code,
                "final_description": r.final_description,
                "is_valid": r.is_valid,
                "api_calls": r.api_calls,
                "estimated_cost_usd": r.estimated_cost_usd,
                "path": [
                    {
                        "level_name": step.level_name,
                        "chosen_code": step.chosen.code,
                        "chosen_description": step.chosen.description,
                        "reasoning": step.chosen.reasoning,
                        "confidence": step.chosen.confidence,
                        "alternative": step.chosen.alternative,
                        "num_alternatives": step.num_alternatives,
                        "prompt_sent": step.prompt_sent,
                        "raw_response": step.raw_response,
                    }
                    for step in r.path
                ],
            }
            top3_details.append(candidate)

        row = {
            "test_number": i,
            "product_description": desc,
            "final_code": result.final_code,
            "taric_description": result.final_description,
            "duty_rate": duty_display,
            "export_country": "EU",
            "import_country": "",
            "confidence_levels": conf_str,
            "chapter_correct": "OK" if chapter_ok else "FAIL",
            "hs4_correct": "OK" if hs4_ok else "FAIL",
            "run_timestamp": run_ts,
            "model": ANTHROPIC_MODEL,
            "graph_nodes": G.number_of_nodes(),
            "top3_codes": [r.final_code for r in results],
            "top3_selection_prompt": result.top3_selection_prompt,
            "top3_selection_response": result.top3_selection_response,
            "top3_results": top3_details,
        }
        new_rows.append(row)

    # ── Summary ──────────────────────────────────────────────────
    n = len(products)
    print(f"\n{'='*60}")
    print(f"Chapter correct: {correct_chapter}/{n} ({100*correct_chapter/n:.0f}%)")
    print(f"HS4 correct:     {correct_hs4}/{n} ({100*correct_hs4/n:.0f}%)")
    print(f"Total cost:      ${total_cost:.4f}")
    print(f"Total API calls: {total_calls}")
    print(f"Avg time:        {total_time/n:.1f}s per product")
    print(f"{'='*60}")

    # ── Append to JSONL ──────────────────────────────────────────
    JSONL_PATH.parent.mkdir(exist_ok=True)
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        for row in new_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nResults appended to: {JSONL_PATH}  ({len(new_rows)} new rows)")


if __name__ == "__main__":
    import sys
    only_from = None
    for arg in sys.argv[1:]:
        if arg.startswith("--from="):
            only_from = int(arg.split("=")[1])
    run_tests(only_from=only_from)
