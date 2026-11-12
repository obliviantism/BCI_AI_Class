"""Build editable course drafts from the completed AJILE12 experiment."""

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
PAPER_DOI = "10.1038/s41597-022-01280-y"
DANDI_DOI = "10.48324/dandi.000055/0.220127.0436"


def document(title, proposal=False):
    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.author = ""
    doc.core_properties.subject = "Brain–computer interfaces course project"
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.74)
    section.bottom_margin = Inches(0.68)
    section.left_margin = section.right_margin = Inches(0.87)
    for name, family, size in (
        ("Normal", "Times New Roman", 11.5),
        ("Title", "Arial", 22),
        ("Subtitle", "Arial", 10),
        ("Heading 1", "Arial", 13),
        ("Heading 2", "Arial", 11),
        ("Caption", "Times New Roman", 10),
    ):
        style = doc.styles[name]
        style.font.name = family
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.italic = False
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.space_before = Pt(0 if name in ("Title", "Subtitle", "Normal") else 8)
        for border in style._element.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
    doc.styles["Title"].font.bold = True
    doc.styles["Caption"].font.bold = False
    doc.styles["Normal"].paragraph_format.line_spacing = 1.13
    doc.styles["Normal"].paragraph_format.space_after = Pt(7)
    doc.styles["Caption"].paragraph_format.line_spacing = 1.07
    doc.styles["Caption"].paragraph_format.space_before = Pt(4)
    if not proposal:
        section.footer_distance = Inches(0.34)
        page = section.footer.paragraphs[0]
        page.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        number = OxmlElement("w:fldSimple")
        number.set(qn("w:instr"), "PAGE")
        page._p.append(number)
    doc.add_paragraph(title, style="Title")
    doc.add_paragraph("Course project proposal" if proposal else "Course project report", style="Subtitle")
    doc.add_paragraph("Group members  [Add names]")
    return doc


def paragraph(doc, body, label=None):
    p = doc.add_paragraph()
    if label:
        p.add_run(label + "  ").bold = True
    p.add_run(body)
    return p


def figure(doc, path, caption):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(path), width=Inches(6.48))
    doc.add_paragraph(caption, style="Caption")


def table(doc, headings, values, widths):
    t = doc.add_table(rows=0, cols=len(headings))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for column, width in zip(t.columns, widths):
        column.width = Inches(width)
    for idx, values_row in enumerate([headings, *values]):
        row = t.add_row()
        for col, (cell, value, width) in enumerate(zip(row.cells, values_row, widths)):
            cell.width = Inches(width)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            if col:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            run.bold = idx == 0
            run.font.size = Pt(10.5)
            if idx == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "E8EFF1")
                cell._tc.get_or_add_tcPr().append(shade)


def build_proposal(path):
    doc = document("Anticipating Natural Wrist Movement from Cortical Signals", proposal=True)
    doc.add_heading("Background and hypothesis", level=1)
    paragraph(doc, "Anticipating natural arm movement could reduce the response delay of assistive brain–computer interfaces. "
              "Natural movements present a harder test than cued movements because conversation, posture and recent activity can covary with a reach. "
              "We will test whether one second of electrocorticography (ECoG) ending at least 300 ms before an annotated right-wrist reach distinguishes "
              "pre-reach windows from matched control windows, and whether this distinction transfers to a second recording day. "
              "Our hypothesis is that pre-reach spectral power carries information that survives context matching and a held-out day.")

    doc.add_heading("Specific aims", level=1)
    paragraph(doc, "Use AJILE12 NWB files for participant sub-01 on recording days 3 and 4. The local recordings contain 156 and 196 right-wrist annotations, "
              "respectively, with 500 Hz ECoG and 30 Hz pose. Cross-check onset timestamps and review 20 development-day traces. Match each event to one nearby "
              "control in the same time block and coarse behavior category, using historical bilateral wrist speed to refine the match. Report screening counts "
              "and verify every ECoG window ends before its assigned cutoff.", "Aim 1. Build and audit matched pre-reach windows.")
    paragraph(doc, "Extract log alpha, beta and high-gamma power from surface GRID electrodes. Fit regularized logistic regression and compare all-band and "
              "single-band models against a constant baseline. Use grouped cross-validation on day 3 to select model settings, then apply the frozen pipeline to "
              "day 4. Use held-out AUROC with a time-block bootstrap interval as the primary outcome and report balanced accuracy and the confusion matrix. "
              "Compare 300, 600, 1,000 and 2,000 ms leads on the same eligible pairs within each day.", "Aim 2. Quantify within-day and cross-day discrimination.")

    doc.add_heading("Feasibility and expected outputs", level=1)
    paragraph(doc, "Both recordings are locally available and small windows can be read without loading entire files. Complete alignment and pairing first, "
              "then develop and freeze the model, run the independent evaluation, and prepare three figures on screening, model performance and lead time. "
              "If pose exclusions limit coverage, report the resulting sample size and uncertainty. Audit the published signal processing when interpreting the "
              "lead time. The study targets observable annotated reaches in a matched offline task.")
    doc.add_heading("Data source", level=2)
    paragraph(doc, f"Peterson et al. Scientific Data 9, 184 (2022). doi:{PAPER_DOI}. AJILE12, DANDI 000055, cited release 0.220127.0436.")
    doc.save(path)


def build_report(path, directory):
    results = json.loads((directory / "results.json").read_text())
    diagnostics = json.loads((directory / "diagnostics.json").read_text())
    day3, day4 = (results[name]["all_bands"] for name in ("development", "cross_day"))
    confusion = day4["confusion"]
    lower, upper = day4["auroc_ci95"]
    development = results["development"]
    cross_day = results["cross_day"]
    gamma = development["high_gamma"], cross_day["high_gamma"]
    fit = results["models"]["all_bands"]
    doc = document("Cross Day Prediction of Natural Wrist Movement from ECoG")

    doc.add_heading("Research question", level=1)
    paragraph(doc, "Does cortical spectral power measured before a natural right-wrist reach distinguish that window from a matched control on another day? "
              f"On the held-out recording, the 300 ms model achieved AUROC {day4['auroc']:.3f} "
              f"(95% block-bootstrap interval {lower:.3f}–{upper:.3f}). The interval includes chance performance.")

    doc.add_heading("Data and matched samples", level=1)
    paragraph(doc, "We used the local AJILE12 NWB recordings for sub-01 on day 3 (156 annotated right-wrist reaches) and day 4 (196). Both nominal 24-hour "
              "files store 500 Hz intracranial data and 30 Hz wrist coordinates [1, 2]. We used the 64 surface GRID contacts as candidates and aligned days by "
              "electrode ID and coordinates. ReachEvents and the reaches table agreed on onset to within 1 ms in both files. Review of 20 day-3 traces from "
              "distinct blocks showed clear movement near some labels, earlier left-wrist activity in others, and occasional pose jumps.")
    paragraph(doc, "Each candidate required bilateral pose and one valid behavior epoch throughout the four seconds from 3 s before to 1 s after its anchor. "
              "The pose screen rejected missing or zero coordinates and raw single-frame displacements above 50 pixels. Controls were chosen on a 0.5 s grid "
              "in the same 30 min block and behavior category, at most 5 min from the event. Controls had no overlapping annotated reach and no right-wrist "
              "excursion above 12 pixels around the anchor. Among eligible controls we minimized differences in bilateral historical speed summaries. "
              "Pose and behavior were used for eligibility and matching. The model received only ECoG.")

    figure(doc, directory / "figure_1_windows_and_screening.png",
           "Figure 1. Each 500-sample ECoG window ends before its event or control anchor. The darker bar is the primary window. "
           "Each scored pair contributes one pre-reach and one control window per lead. The two recordings used the same screening rules.")
    paragraph(doc, "The pose rule removed 73 events on day 3 and 145 on day 4, all triggering the frame-jump criterion. Epoch boundaries removed two events "
              "each day and a block boundary removed one more on day 4. One matched development pair failed ECoG quality screening. "
              f"The primary analysis retained {day3['pairs']} development pairs and {day4['pairs']} held-out pairs.")

    doc.add_page_break()
    doc.add_heading("Spectral features and evaluation", level=1)
    paragraph(doc, "For the primary analysis we extracted exactly 500 ECoG samples from the half-open interval [−1.3, −0.3) s relative to the anchor. "
              "Time blocks and the full span of windows for each anchor prevented shared ECoG samples across anchors. We flagged nonfinite, flat, zero-run "
              "or large-amplitude segments and retained channels with at least 95% valid primary training windows. A pair was dropped if either window "
              "failed on a retained contact. We detrended each segment by subtracting its mean and used a Hann periodogram to compute log power in alpha "
              "(8–<13 Hz), beta (13–<30 Hz), and high gamma (76–100 Hz).")
    paragraph(doc, "On day 3, five grouped folds held out entire 30 min blocks. We fit the channel mask and feature standardization inside each training "
              "fold and selected the logistic regression penalty by mean validation AUROC. We selected the threshold by maximizing balanced accuracy on "
              f"out-of-fold scores. The frozen all-band model used {len(fit['final_channel_ids'])} contacts, C = {fit['c']:.2f}, and a score threshold of "
              f"{fit['threshold']:.3f}. Day 4 was scored with the frozen model. For intervals, we resampled scored time blocks 2,000 times, keeping each "
              "event–control pair intact. Day-3 estimates are descriptive because the folds also supported model selection.")
    doc.add_heading("Primary and frequency band results", level=1)
    figure(doc, directory / "figure_2_model_comparison.png",
           f"Figure 2. AUROC at 300 ms on day 3 ({day3['pairs']} pairs, {day3['blocks']} blocks) and day 4 "
           f"({day4['pairs']} pairs, {day4['blocks']} blocks). Bars are 95% block-bootstrap intervals. The constant model has AUROC 0.50.")
    paragraph(doc, f"Day-3 all-band AUROC was {day3['auroc']:.3f}. Day-4 balanced accuracy was {day4['balanced_accuracy']:.1%} (95% interval "
              f"{day4['balanced_accuracy_ci95'][0]:.1%}–{day4['balanced_accuracy_ci95'][1]:.1%}), sensitivity {day4['sensitivity']:.2%}, "
              f"and specificity {day4['specificity']:.1%}. The threshold classified only {confusion['tp'] + confusion['fp']} of "
              f"{2 * day4['pairs']} windows as pre-reach. High gamma had the highest day-3 AUROC ({gamma[0]['auroc']:.3f}) among the single-band models "
              f"but reached {gamma[1]['auroc']:.3f} on day 4. All day-4 single-band intervals included 0.50.")
    table(doc, ("Actual class", "Predicted control", "Predicted pre-reach"), [
        ("Matched control", confusion["tn"], confusion["fp"]),
        ("Pre-reach window", confusion["fn"], confusion["tp"]),
    ], (2.5, 2, 1.98))
    doc.add_paragraph("Table 1. Held-out confusion matrix for the frozen 300 ms all-band model.", style="Caption")

    doc.add_page_break()
    doc.add_heading("Lead time and error review", level=1)
    figure(doc, directory / "figure_3_lead_time.png",
           "Figure 3. All-band models at four prespecified lead times, using the same eligible pairs within each day. "
           "Intervals are 95% block-bootstrap intervals. Points are slightly offset horizontally for legibility.")
    lead_scores = ", ".join(f"{cross_day[f'common_{lead}']['auroc']:.3f}" for lead in (300, 600, 1000, 2000))
    d3 = diagnostics["development"]["reach"]
    d4 = diagnostics["cross_day"]["reach"]
    paragraph(doc, f"Held-out AUROCs were {lead_scores} for 300, 600, 1,000 and 2,000 ms, respectively. All intervals included 0.50, "
              "and performance showed no consistent change with lead time. The three highest-scoring held-out controls showed no obvious sustained right-wrist "
              "reach near the control anchor in the pose traces. One showed brief tracking jumps. Left-wrist motion was visible after some control anchors.")
    paragraph(doc, f"The cohorts differed across days. TV accounted for {d3['behavior']['TV']}/{d3['n']} scored pairs on day 3 and "
              f"{d4['behavior']['TV']}/{d4['n']} on day 4. The median of the per-window GRID peak-to-peak summaries among pre-reach windows "
              f"was {d3['median_pose_and_signal']['median_grid_ptp_uv']:.0f} µV on day 3 and "
              f"{d4['median_pose_and_signal']['median_grid_ptp_uv']:.0f} µV on day 4. These differences are descriptive and cannot establish "
              "why the frequency-band results changed.")

    doc.add_heading("Interpretation and limitations", level=1)
    paragraph(doc, "The primary model provided little evidence of reliable cross-day discrimination in this matched cohort. The pose-jump rule may also "
              "remove real fast movements, and attrition was greater on day 4. Subtle motion, unannotated reaches, other body movements and clinical recording "
              "artifacts may remain. The sample represents one participant, and intervals measure variability among sampled time blocks. Event-centered matching "
              "does not estimate continuous false alarms or directly measure subjective intention.")
    paragraph(doc, "Replacing released ECoG from the cutoff onward left feature vectors and scores unchanged in all 30 sampled checks. The authors report "
              "filtering and downsampling before release [1]. The exact future dependency of those operations could not be verified from the public "
              "documentation and analysis code. The 2 s result is a sensitivity analysis. The inference concerns pre-annotation windows in the released NWB.")
    doc.add_heading("Contributions", level=2)
    paragraph(doc, "[Add verified contributions for each group member before submission.]")
    doc.add_heading("References", level=2)
    paragraph(doc, f"1. Peterson SM, Singh SH, Dichter B, Scheid MR, Rao RPN, Brunton BW. AJILE12. Scientific Data 9, 184 (2022). doi:{PAPER_DOI}.")
    paragraph(doc, f"2. Peterson SM et al. AJILE12, DANDI 000055, cited release 0.220127.0436. doi:{DANDI_DOI}. Local file hashes are in the data manifest.")
    doc.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "output")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    build_proposal(args.out / "AJILE12_Proposal.docx")
    build_report(args.out / "AJILE12_Final_Report.docx", args.results)


if __name__ == "__main__":
    main()
