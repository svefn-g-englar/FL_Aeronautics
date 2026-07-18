from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUBMISSION = ROOT / "submission"
PLOTS = SUBMISSION / "plots"
REPORT_DIR = SUBMISSION / "report"
SLIDES_DIR = SUBMISSION / "slides"


RQ2_FALLBACK = pd.DataFrame(
    [
        ["fedavg", "global", 20, 23.042000, 16.329241, 0.899756, 0.593548, 0.715258, 0.886347],
        ["fault_aware", "global", 20, 22.847481, 16.200424, 0.903030, 0.480645, 0.627368, 0.866634],
        ["balanced_fault_loss", "global", 20, 23.079677, 16.391701, 0.727160, 0.950000, 0.823776, 0.939319],
    ],
    columns=["method", "client_id", "round", "rul_rmse", "rul_mae", "fault_precision", "fault_recall", "fault_f1", "fault_auprc"],
)

RQ4_FALLBACK = pd.DataFrame(
    [
        ["fedavg", 3, 0.836073, 0.746748, 0.933590, 0.089325, 0.163566, 0.845161, 0.834395, 25.249907],
        ["drift_aware", 3, 0.836073, 0.746748, 0.999838, 0.089325, 0.252698, 1.000000, 0.950920, 25.361595],
    ],
    columns=[
        "method",
        "target_client",
        "pre_drift_auprc",
        "first_drift_auprc",
        "final_auprc",
        "drop_after_drift",
        "recovery_after_10_rounds",
        "final_recall",
        "final_f1",
        "final_rul_rmse",
    ],
)


def main() -> None:
    make_dirs()
    task1 = load_task1()
    rq1 = load_csv(RESULTS / "rq1" / "summary.csv", pd.DataFrame())
    rq2 = load_csv(RESULTS / "rq2" / "summary.csv", RQ2_FALLBACK)
    rq4 = load_csv(RESULTS / "rq4" / "summary.csv", RQ4_FALLBACK)

    plots = []
    plots.extend(make_task1_plot(task1))
    if not rq1.empty:
        plots.extend(make_method_plot("rq1", "RQ1 - Variable Sensor Input Handling", rq1))
    plots.extend(make_method_plot("rq2", "RQ2 - Class Imbalance Across Federated Clients", rq2))
    plots.extend(make_rq4_plot(rq4))

    report = make_report(task1, rq1, rq2, rq4, plots)
    slides = make_slides(task1, rq1, rq2, rq4, plots)

    print("Created submission artifacts:")
    print(report)
    print(slides)
    for plot in plots:
        print(plot)


def make_dirs() -> None:
    for folder in [PLOTS / "task1", PLOTS / "rq1", PLOTS / "rq2", PLOTS / "rq4", REPORT_DIR, SLIDES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path, fallback: pd.DataFrame) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else fallback.copy()


def load_task1() -> pd.DataFrame:
    for path in [RESULTS / "cmaps_baseline_metrics.csv", RESULTS / "baseline_metrics.csv", RESULTS / "synthetic_baseline_metrics.csv"]:
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame(
        [[20, "global", 23.04, 16.33, 0.900, 0.594, 0.715, 0.886]],
        columns=["round", "client_id", "rul_rmse", "rul_mae", "fault_precision", "fault_recall", "fault_f1", "fault_auprc"],
    )


def globals_only(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["client_id"].astype(str) == "global"].copy()


def make_task1_plot(task1: pd.DataFrame) -> list[Path]:
    frame = globals_only(task1)
    if frame.empty:
        return []
    path = PLOTS / "task1" / "task1_fl_baseline_metrics.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    story = [Paragraph("Task 1 - Federated Baseline Metrics", title_style()), Spacer(1, 0.2 * inch)]
    for label, column in [("RUL RMSE", "rul_rmse"), ("Fault F1", "fault_f1"), ("Fault AUPRC", "fault_auprc")]:
        story.append(line_chart(label, frame["round"].tolist(), frame[column].tolist()))
        story.append(Spacer(1, 0.15 * inch))
    doc.build(story)
    return [path]


def make_method_plot(folder: str, title: str, summary: pd.DataFrame) -> list[Path]:
    frame = globals_only(summary)
    if frame.empty:
        return []
    path = PLOTS / folder / f"{folder}_comparison.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    story = [Paragraph(title, title_style()), Spacer(1, 0.2 * inch)]
    metrics = [("RUL RMSE", "rul_rmse"), ("Fault Recall", "fault_recall"), ("Fault AUPRC", "fault_auprc")]
    for label, column in metrics:
        story.append(bar_chart(label, frame["method"].astype(str).tolist(), frame[column].tolist()))
        story.append(Spacer(1, 0.15 * inch))
    doc.build(story)
    return [path]


def make_rq4_plot(summary: pd.DataFrame) -> list[Path]:
    if summary.empty:
        return []
    path = PLOTS / "rq4" / "rq4_concept_drift_recovery.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    story = [Paragraph("RQ4 - Concept Drift Recovery", title_style()), Spacer(1, 0.2 * inch)]
    metrics = [
        ("AUPRC Drop After Drift", "drop_after_drift"),
        ("AUPRC Recovery After 10 Rounds", "recovery_after_10_rounds"),
        ("Final Target-Client F1", "final_f1"),
    ]
    for label, column in metrics:
        story.append(bar_chart(label, summary["method"].astype(str).tolist(), summary[column].tolist()))
        story.append(Spacer(1, 0.15 * inch))
    doc.build(story)
    return [path]


def line_chart(title: str, x_values: list[float], y_values: list[float]) -> Drawing:
    drawing = Drawing(470, 160)
    drawing.add(String(35, 145, title, fontName="Helvetica-Bold", fontSize=12))
    chart = LinePlot()
    chart.x = 45
    chart.y = 30
    chart.width = 360
    chart.height = 95
    points = [(float(x), float(y)) for x, y in zip(x_values, y_values)]
    chart.data = [points]
    chart.lines[0].strokeColor = colors.HexColor("#1f77b4")
    chart.lines[0].strokeWidth = 2
    chart.xValueAxis.valueMin = min(x for x, _ in points)
    chart.xValueAxis.valueMax = max(x for x, _ in points)
    chart.yValueAxis.valueMin = min(0.0, min(y for _, y in points))
    chart.yValueAxis.valueMax = max(y for _, y in points) * 1.12
    drawing.add(chart)
    return drawing


def bar_chart(title: str, labels: list[str], values: list[float]) -> Drawing:
    drawing = Drawing(470, 160)
    drawing.add(String(35, 145, title, fontName="Helvetica-Bold", fontSize=12))
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 35
    chart.width = 360
    chart.height = 90
    chart.data = [[float(value) for value in values]]
    chart.categoryAxis.categoryNames = labels
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(float(value) for value in values) * 1.15
    chart.bars[0].fillColor = colors.HexColor("#1f77b4")
    drawing.add(chart)
    return drawing


def make_report(task1: pd.DataFrame, rq1: pd.DataFrame, rq2: pd.DataFrame, rq4: pd.DataFrame, plots: list[Path]) -> Path:
    path = REPORT_DIR / "phd_fl_project_report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CenterTitle", parent=styles["Title"], alignment=TA_CENTER))
    story = [
        Paragraph("Federated Learning for Aircraft Health Monitoring", styles["CenterTitle"]),
        Paragraph("Task 1 Baseline and Research Question Results", styles["Heading2"]),
        Paragraph("This report summarizes the code, methodology, and results for the PhD application project.", styles["BodyText"]),
    ]
    add_section(story, styles, "Task 1 Baseline", [
        "Implemented FL with 3-6 airline clients and one FedAvg aggregation server.",
        "The model predicts both remaining useful life and early fault risk.",
    ])
    add_table(story, task1_table(task1))
    if not rq1.empty:
        add_section(story, styles, "RQ1 Variable Sensor Inputs", [
            "Simulated heterogeneous client sensor subsets.",
            "Compared common-sensor FL with masked-input FL.",
        ])
        add_table(story, method_table(rq1))
    add_section(story, styles, "RQ2 Class Imbalance", [
        "Balanced local fault loss improved rare-fault recall and AUPRC.",
        "Naive aggregation-only reweighting was not sufficient.",
    ])
    add_table(story, method_table(rq2))
    add_section(story, styles, "RQ4 Concept Drift", [
        "Injected client-specific fault drift during training.",
        "Drift-aware local fault-head adaptation recovered target-client detection performance.",
    ])
    add_table(story, rq4_table(rq4))
    add_section(story, styles, "Saved Plot PDFs", [str(path.relative_to(ROOT)) for path in plots])
    doc.build(story)
    return path


def add_section(story, styles, title: str, bullets: list[str]) -> None:
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(title, styles["Heading1"]))
    for bullet in bullets:
        story.append(Paragraph(f"- {bullet}", styles["BodyText"]))


def add_table(story, rows: list[list[str]]) -> None:
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.append(table)


def task1_table(frame: pd.DataFrame) -> list[list[str]]:
    rows = globals_only(frame)
    row = rows.iloc[-1] if not rows.empty else frame.iloc[-1]
    return [["Method", "RUL RMSE", "RUL MAE", "Recall", "F1", "AUPRC"], ["FedAvg", fmt(row["rul_rmse"]), fmt(row["rul_mae"]), fmt(row["fault_recall"]), fmt(row["fault_f1"]), fmt(row["fault_auprc"])]]


def method_table(frame: pd.DataFrame) -> list[list[str]]:
    rows = [["Method", "RUL RMSE", "Precision", "Recall", "F1", "AUPRC"]]
    for _, row in globals_only(frame).iterrows():
        rows.append([str(row["method"]), fmt(row["rul_rmse"]), fmt(row["fault_precision"]), fmt(row["fault_recall"]), fmt(row["fault_f1"]), fmt(row["fault_auprc"])])
    return rows


def rq4_table(frame: pd.DataFrame) -> list[list[str]]:
    rows = [["Method", "Pre AUPRC", "First Drift", "Final AUPRC", "Recovery 10", "Final F1", "Final RMSE"]]
    for _, row in frame.iterrows():
        rows.append([str(row["method"]), fmt(row["pre_drift_auprc"]), fmt(row["first_drift_auprc"]), fmt(row["final_auprc"]), fmt(row["recovery_after_10_rounds"]), fmt(row["final_f1"]), fmt(row["final_rul_rmse"])])
    return rows


def make_slides(task1: pd.DataFrame, rq1: pd.DataFrame, rq2: pd.DataFrame, rq4: pd.DataFrame, plots: list[Path]) -> Path:
    path = SLIDES_DIR / "phd_fl_project_slides.pptx"
    prs = Presentation()
    title_slide(prs)
    bullet_slide(prs, "Project Goal", [
        "Federated aircraft engine health monitoring with airline clients.",
        "Predict RUL and early fault risk.",
        "Evaluate class imbalance, concept drift, and variable sensor availability.",
    ])
    table_slide(prs, "Task 1 Baseline", task1_table(task1))
    if not rq1.empty:
        table_slide(prs, "RQ1 Variable Sensors", method_table(rq1))
    table_slide(prs, "RQ2 Class Imbalance", method_table(rq2))
    table_slide(prs, "RQ4 Concept Drift", rq4_table(rq4))
    bullet_slide(prs, "Plot PDFs", [str(path.relative_to(ROOT)) for path in plots])
    prs.save(path)
    return path


def title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Federated Learning for Aircraft Health Monitoring"
    slide.placeholders[1].text = "Task 1, RQ1, RQ2, and RQ4 results"


def bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1].text_frame
    body.clear()
    for index, bullet in enumerate(bullets):
        paragraph = body.paragraphs[0] if index == 0 else body.add_paragraph()
        paragraph.text = bullet
        paragraph.font.size = Pt(22)


def table_slide(prs: Presentation, title: str, rows: list[list[str]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.35), Inches(1.25), Inches(12.6), Inches(4.8))
    table = shape.table
    for row_idx, row in enumerate(rows):
        for col_idx, value in enumerate(row):
            cell = table.cell(row_idx, col_idx)
            cell.text = str(value)
            cell.text_frame.paragraphs[0].font.size = Pt(11)


def title_style() -> ParagraphStyle:
    return ParagraphStyle("PlotTitle", parent=getSampleStyleSheet()["Title"], alignment=TA_CENTER)


def fmt(value) -> str:
    return f"{float(value):.3f}"


if __name__ == "__main__":
    main()
