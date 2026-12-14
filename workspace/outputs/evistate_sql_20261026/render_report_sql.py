"""Generate the corrected report query without editing the historical receipt."""

from pathlib import Path

SOURCE = Path(
    "/Users/bytedance/Documents/0_evi_state_project/data_engineering/"
    "deliverables/evistate_today_7d/01_report_metrics_20260922_20261021.sql"
)


def main() -> None:
    sql = SOURCE.read_text()
    old = "date BETWEEN '20260922' AND '20261021'"
    if sql.count(old) != 6:
        raise ValueError("Expected six physical date predicates. Review source before rendering.")
    sql = sql.replace(old, "date BETWEEN '20260923' AND '20261022'")
    sql = sql.replace("Decision dates: 20260922-20261021",
                      "Decision dates: 20260923-20261022")
    if "20260922" in sql or "20261021" in sql:
        raise ValueError("Unexpected old-date reference remains.")
    output = Path(__file__).with_name("01_report_metrics_20260923_20261022.sql")
    with output.open("x") as file:
        file.write(sql)
    print(output)


if __name__ == "__main__":
    main()
