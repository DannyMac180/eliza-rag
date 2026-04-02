from pathlib import Path

from eliza_rag.preprocessing import build_chunks_for_filing


def test_build_chunks_extracts_sections(tmp_path: Path) -> None:
    filing = tmp_path / "TEST_10K_2024Q3_2024-11-01_full.txt"
    filing.write_text(
        "\n".join(
            [
                "Company: Test Corp",
                "Ticker: TEST",
                "Filing Type: 10-K (Annual Report)",
                "Filing Date: 2024-11-01",
                "Report Period: 2024-09-30",
                "============================================================",
                "TABLE OF CONTENTS",
                "Item 1. Business",
                "Item 1A. Risk Factors",
                "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations",
                "",
                "Item 1. Business",
                "Test Corp sells useful products to regulated enterprises.",
                "",
                "Item 1A. Risk Factors",
                "Supply chain concentration and regulatory change are the primary risks.",
                "",
                "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations",
                "Revenue grew because subscription renewals improved year over year.",
            ]
        ),
        encoding="utf-8",
    )

    chunks = build_chunks_for_filing(filing, max_chunk_chars=400)

    assert chunks
    assert any(chunk.section_key == "risk_factors" for chunk in chunks)
    assert any(chunk.section_key == "mda" for chunk in chunks)
    assert all(chunk.metadata.ticker == "TEST" for chunk in chunks)
