"""
LoanSense PDF Report Generator
Generates downloadable PDF prediction reports using ReportLab.
"""
import io
import base64
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


def generate_pdf_report(prediction_data):
    """
    Generate a PDF report for a loan prediction.
    prediction_data: dict with keys: inputs, result, probability, risk_level,
                     explanation, model_name, shap_chart_b64, username
    Returns: bytes (PDF content)
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                             rightMargin=2*cm, leftMargin=2*cm,
                             topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    story = []

    # -- Header --
    header_style = ParagraphStyle('Header', parent=styles['Title'],
                                   fontSize=22, textColor=colors.HexColor('#4361ee'),
                                   spaceAfter=4, alignment=TA_CENTER)
    sub_style = ParagraphStyle('Sub', parent=styles['Normal'],
                                fontSize=10, textColor=colors.grey,
                                alignment=TA_CENTER, spaceAfter=12)

    story.append(Paragraph("LoanSense", header_style))
    story.append(Paragraph("Loan Risk Assessment Report", sub_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#4361ee')))
    story.append(Spacer(1, 0.4*cm))

    # -- Meta --
    meta_style = ParagraphStyle('Meta', parent=styles['Normal'], fontSize=9, textColor=colors.grey)
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}  |  "
                            f"Applicant: {prediction_data.get('username', 'N/A')}  |  "
                            f"Model: {prediction_data.get('model_name', 'N/A')}", meta_style))
    story.append(Spacer(1, 0.5*cm))

    # -- Result Banner --
    result = prediction_data.get('result', 'Unknown')
    prob = prediction_data.get('probability', 0)
    # probability may be stored as 0-1 float or 0-100 float
    prob_pct = prob if prob > 1 else prob * 100
    risk = prediction_data.get('risk_level', 'N/A') or 'N/A'
    result_color = colors.HexColor('#22c55e') if result == 'Approved' else colors.HexColor('#ef4444')
    risk_color = {'Low': colors.HexColor('#22c55e'),
                  'Medium': colors.HexColor('#f59e0b'),
                  'High': colors.HexColor('#ef4444')}.get(risk, colors.HexColor('#64748b'))

    result_data = [
        ['Loan Decision', 'Approval Probability', 'Risk Level'],
        [result, f"{prob_pct:.1f}%", risk],
    ]
    result_table = Table(result_data, colWidths=[5.5*cm, 5.5*cm, 5.5*cm])
    result_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (0, 1), result_color),
        ('BACKGROUND', (2, 1), (2, 1), risk_color),
        ('TEXTCOLOR', (0, 1), (-1, 1), colors.white),
        ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, 1), 13),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (1, 1), (-1, 1), [colors.HexColor('#f8fafc')]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('ROUNDEDCORNERS', [4]),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 0.6*cm))

    # -- Input Summary --
    section_style = ParagraphStyle('Section', parent=styles['Heading2'],
                                    fontSize=12, textColor=colors.HexColor('#1e293b'),
                                    spaceBefore=8, spaceAfter=6)
    story.append(Paragraph("Applicant Input Summary", section_style))

    inputs = prediction_data.get('inputs', {})
    input_rows = [['Field', 'Value']] + [[k, str(v).replace('₹', 'Rs. ')] for k, v in inputs.items()]
    input_table = Table(input_rows, colWidths=[8*cm, 8*cm])
    input_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4361ee')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f4ff')]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(input_table)
    story.append(Spacer(1, 0.6*cm))

    # -- SHAP Chart --
    chart_b64 = prediction_data.get('shap_chart_b64')
    if chart_b64:
        story.append(Paragraph("Key Decision Factors (SHAP Analysis)", section_style))
        img_data = base64.b64decode(chart_b64)
        img_buf = io.BytesIO(img_data)
        rl_img = RLImage(img_buf, width=14*cm, height=5*cm)
        story.append(rl_img)
        story.append(Spacer(1, 0.3*cm))

    # -- Plain English Explanation --
    explanation = prediction_data.get('explanation', '')
    if explanation:
        story.append(Paragraph("Plain Language Explanation", section_style))
        exp_style = ParagraphStyle('Exp', parent=styles['Normal'],
                                    fontSize=10, leading=15, textColor=colors.HexColor('#374151'),
                                    borderColor=colors.HexColor('#4361ee'), borderWidth=1,
                                    borderPadding=8, backColor=colors.HexColor('#eff6ff'))
        story.append(Paragraph(explanation, exp_style))
        story.append(Spacer(1, 0.6*cm))

    # -- Disclaimer --
    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
    story.append(Spacer(1, 0.3*cm))
    disclaimer_style = ParagraphStyle('Disclaimer', parent=styles['Normal'],
                                       fontSize=8, textColor=colors.grey,
                                       alignment=TA_JUSTIFY)
    story.append(Paragraph(
        "<b>DISCLAIMER:</b> This report is generated by an ML model for informational purposes only "
        "and does not constitute a financial or credit decision. The predictions are based on "
        "historical data patterns and may not reflect individual circumstances. Always consult a "
        "qualified financial advisor before making any credit or lending decisions. LoanSense is "
        "not liable for any financial decisions made based on this report.",
        disclaimer_style
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()
