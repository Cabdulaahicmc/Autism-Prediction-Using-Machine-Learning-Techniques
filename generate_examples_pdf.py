"""Generate 10 NeuroScreen example screenings in one combined PDF."""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_VENV_PY = os.path.join(_ROOT, 'path', 'to', 'venv', 'bin', 'python3')


def _maybe_use_project_venv():
    """Re-run with the project venv when deps are missing (e.g. fpdf2)."""
    if not os.path.isfile(_VENV_PY):
        return
    if os.path.normpath(sys.executable) == os.path.normpath(_VENV_PY):
        return
    try:
        import fpdf  # noqa: F401
    except ImportError:
        os.execv(_VENV_PY, [_VENV_PY, *sys.argv])


_maybe_use_project_venv()

from datetime import datetime

from fpdf import FPDF

from app import (
    MODELS,
    _build_adhd_features,
    _build_anxiety_features,
    _build_autism_features,
    _build_id_features,
    _format_prediction,
)

CONDITION_TITLES = {
    'autism': 'Autism Spectrum Disorder (ASD)',
    'adhd': 'ADHD',
    'anxiety': 'Anxiety',
    'id': 'Intellectual Disability (ID)',
}

ORDER = ['autism', 'adhd', 'anxiety', 'id']


def _base_aq(scores):
    return {f'A{i}_Score': scores[i - 1] for i in range(1, 11)}


def _adhd_q(inattention, hyperactivity):
    data = {}
    for i, v in enumerate(inattention, start=1):
        data[f'Q1_{i}'] = v
    for i, v in enumerate(hyperactivity, start=1):
        data[f'Q2_{i}'] = v
    return data


EXAMPLES = [
    {
        'title': 'Example 1 - Low-risk adult (baseline screening)',
        'profile': 'Male, 28, few AQ-10 positives, stable sleep and low stress.',
        'payload': {
            **_base_aq([0, 0, 0, 1, 0, 0, 0, 0, 0, 0]),
            'age': 28, 'gender': 1, 'ethnicity': 9, 'jundice': 0, 'austim': 0,
            'contry_of_res': 0, 'used_app_before': 0, 'relation': 0,
            'adhd_age': 28, 'adhd_gender': 1, 'Educational_Level': 2,
            'Family_History': 0, 'Sleep_Hours': 8, 'Daily_Activity_Hours': 7,
            **_adhd_q([0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]),
            'Daily_Phone_Usage_Hours': 2, 'Daily_Walking_Running_Hours': 1.5,
            'Focus_Score_Video': 7, 'Daily_Coffee_Tea_Consumption': 1,
            'Difficulty_Organizing_Tasks': 0, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 0,
            'anxiety_age': 28, 'Gender': 0, 'Education_Level': 2,
            'Employment_Status': 1, 'anxiety_sleep': 7.5, 'Physical_Activity_Hrs': 2,
            'Social_Support_Score': 7, 'Depression_Score': 3, 'Stress_Level': 3,
            'Family_History_Mental_Illness': 0, 'Chronic_Illnesses': 0,
            'Therapy': 0, 'Meditation': 0, 'Financial_Stress': 3,
            'Work_Stress': 4, 'Self_Esteem_Score': 7, 'Life_Satisfaction_Score': 7,
            'Loneliness_Score': 2,
        },
    },
    {
        'title': 'Example 2 - Elevated ASD indicators',
        'profile': 'Female, 22, high AQ-10 score (8/10), family history of autism.',
        'payload': {
            **_base_aq([1, 1, 1, 1, 0, 0, 1, 1, 1, 1]),
            'age': 22, 'gender': 0, 'ethnicity': 0, 'jundice': 0, 'austim': 1,
            'contry_of_res': 5, 'used_app_before': 0, 'relation': 0,
            'adhd_age': 22, 'adhd_gender': 2, 'Educational_Level': 1,
            'Family_History': 1, 'Sleep_Hours': 6.5, 'Daily_Activity_Hours': 4,
            **_adhd_q([1, 1, 2, 1, 1, 1, 2, 1, 1], [0, 1, 0, 1, 0, 1, 0, 1, 0]),
            'Daily_Phone_Usage_Hours': 4, 'Daily_Walking_Running_Hours': 0.5,
            'Focus_Score_Video': 4, 'Daily_Coffee_Tea_Consumption': 2,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 1,
            'anxiety_age': 22, 'Gender': 1, 'Education_Level': 1,
            'Employment_Status': 0, 'anxiety_sleep': 6, 'Physical_Activity_Hrs': 0.8,
            'Social_Support_Score': 5, 'Depression_Score': 6, 'Stress_Level': 6,
            'Family_History_Mental_Illness': 1, 'Chronic_Illnesses': 0,
            'Therapy': 0, 'Meditation': 0, 'Financial_Stress': 5,
            'Work_Stress': 6, 'Self_Esteem_Score': 5, 'Life_Satisfaction_Score': 5,
            'Loneliness_Score': 5,
        },
    },
    {
        'title': 'Example 3 - School-age ADHD pattern',
        'profile': 'Boy, 9, high inattention and hyperactivity questionnaire scores.',
        'payload': {
            **_base_aq([0, 1, 0, 1, 0, 0, 0, 1, 0, 0]),
            'age': 9, 'gender': 1, 'ethnicity': 3, 'jundice': 0, 'austim': 0,
            'contry_of_res': 10, 'used_app_before': 0, 'relation': 1,
            'adhd_age': 9, 'adhd_gender': 1, 'Educational_Level': 0,
            'Family_History': 0, 'Sleep_Hours': 9, 'Daily_Activity_Hours': 8,
            **_adhd_q([3, 3, 2, 3, 2, 3, 2, 3, 2], [3, 2, 3, 3, 2, 3, 3, 2, 3]),
            'Daily_Phone_Usage_Hours': 3, 'Daily_Walking_Running_Hours': 1,
            'Focus_Score_Video': 3, 'Daily_Coffee_Tea_Consumption': 0,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 1,
            'Anxiety_Depression_Levels': 2,
            'anxiety_age': 9, 'Gender': 0, 'Education_Level': 0,
            'Employment_Status': 0, 'anxiety_sleep': 8, 'Physical_Activity_Hrs': 3,
            'Social_Support_Score': 6, 'Depression_Score': 4, 'Stress_Level': 4,
            'Family_History_Mental_Illness': 0, 'Chronic_Illnesses': 0,
            'Therapy': 0, 'Meditation': 0, 'Financial_Stress': 2,
            'Work_Stress': 1, 'Self_Esteem_Score': 6, 'Life_Satisfaction_Score': 6,
            'Loneliness_Score': 3,
        },
    },
    {
        'title': 'Example 4 - Elevated anxiety and stress',
        'profile': 'Female, 34, poor sleep, high work/financial stress, low social support.',
        'payload': {
            **_base_aq([0, 0, 1, 0, 0, 0, 1, 0, 0, 1]),
            'age': 34, 'gender': 0, 'ethnicity': 6, 'jundice': 0, 'austim': 0,
            'contry_of_res': 20, 'used_app_before': 1, 'relation': 0,
            'adhd_age': 34, 'adhd_gender': 2, 'Educational_Level': 2,
            'Family_History': 0, 'Sleep_Hours': 5, 'Daily_Activity_Hours': 3,
            **_adhd_q([1, 1, 1, 2, 1, 1, 2, 1, 1], [0, 1, 0, 1, 0, 0, 1, 0, 0]),
            'Daily_Phone_Usage_Hours': 5, 'Daily_Walking_Running_Hours': 0.3,
            'Focus_Score_Video': 4, 'Daily_Coffee_Tea_Consumption': 4,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 3,
            'anxiety_age': 34, 'Gender': 1, 'Education_Level': 2,
            'Employment_Status': 1, 'anxiety_sleep': 5, 'Physical_Activity_Hrs': 0.5,
            'Social_Support_Score': 2, 'Depression_Score': 14, 'Stress_Level': 9,
            'Family_History_Mental_Illness': 1, 'Chronic_Illnesses': 0,
            'Therapy': 1, 'Meditation': 0, 'Financial_Stress': 9,
            'Work_Stress': 9, 'Self_Esteem_Score': 3, 'Life_Satisfaction_Score': 3,
            'Loneliness_Score': 8,
        },
    },
    {
        'title': 'Example 5 - ID screening (mixed AQ profile)',
        'profile': 'Male, 41, uneven AQ responses and learning-related concerns.',
        'payload': {
            **_base_aq([1, 0, 1, 0, 1, 0, 1, 0, 1, 0]),
            'age': 41, 'gender': 1, 'ethnicity': 4, 'jundice': 1, 'austim': 0,
            'contry_of_res': 15, 'used_app_before': 0, 'relation': 2,
            'adhd_age': 41, 'adhd_gender': 1, 'Educational_Level': 1,
            'Family_History': 0, 'Sleep_Hours': 7, 'Daily_Activity_Hours': 5,
            **_adhd_q([1, 1, 2, 1, 2, 1, 2, 1, 2], [1, 0, 1, 0, 1, 0, 1, 0, 1]),
            'Daily_Phone_Usage_Hours': 2, 'Daily_Walking_Running_Hours': 0.8,
            'Focus_Score_Video': 4, 'Daily_Coffee_Tea_Consumption': 1,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 1,
            'Anxiety_Depression_Levels': 1,
            'anxiety_age': 41, 'Gender': 0, 'Education_Level': 1,
            'Employment_Status': 2, 'anxiety_sleep': 7, 'Physical_Activity_Hrs': 1.2,
            'Social_Support_Score': 5, 'Depression_Score': 7, 'Stress_Level': 5,
            'Family_History_Mental_Illness': 0, 'Chronic_Illnesses': 1,
            'Therapy': 0, 'Meditation': 0, 'Financial_Stress': 6,
            'Work_Stress': 5, 'Self_Esteem_Score': 4, 'Life_Satisfaction_Score': 4,
            'Loneliness_Score': 5,
        },
    },
    {
        'title': 'Example 6 - Young adult, moderate multi-domain risk',
        'profile': 'Non-binary-coded profile (female index), age 19, moderate AQ and lifestyle factors.',
        'payload': {
            **_base_aq([1, 0, 1, 1, 0, 0, 1, 1, 0, 1]),
            'age': 19, 'gender': 0, 'ethnicity': 1, 'jundice': 0, 'austim': 0,
            'contry_of_res': 8, 'used_app_before': 0, 'relation': 0,
            'adhd_age': 19, 'adhd_gender': 2, 'Educational_Level': 1,
            'Family_History': 1, 'Sleep_Hours': 6, 'Daily_Activity_Hours': 5,
            **_adhd_q([2, 2, 1, 2, 2, 1, 2, 2, 1], [2, 1, 2, 2, 1, 2, 1, 2, 2]),
            'Daily_Phone_Usage_Hours': 6, 'Daily_Walking_Running_Hours': 0.4,
            'Focus_Score_Video': 4, 'Daily_Coffee_Tea_Consumption': 3,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 2,
            'anxiety_age': 19, 'Gender': 1, 'Education_Level': 1,
            'Employment_Status': 0, 'anxiety_sleep': 6, 'Physical_Activity_Hrs': 1,
            'Social_Support_Score': 4, 'Depression_Score': 9, 'Stress_Level': 7,
            'Family_History_Mental_Illness': 1, 'Chronic_Illnesses': 0,
            'Therapy': 0, 'Meditation': 1, 'Financial_Stress': 7,
            'Work_Stress': 5, 'Self_Esteem_Score': 4, 'Life_Satisfaction_Score': 4,
            'Loneliness_Score': 6,
        },
    },
    {
        'title': 'Example 7 - Teen with inattention focus',
        'profile': 'Girl, 14, mostly inattention symptoms, organized hyperactivity low.',
        'payload': {
            **_base_aq([0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
            'age': 14, 'gender': 0, 'ethnicity': 9, 'jundice': 0, 'austim': 0,
            'contry_of_res': 12, 'used_app_before': 0, 'relation': 1,
            'adhd_age': 14, 'adhd_gender': 2, 'Educational_Level': 0,
            'Family_History': 0, 'Sleep_Hours': 7.5, 'Daily_Activity_Hours': 6,
            **_adhd_q([3, 2, 3, 2, 3, 2, 3, 2, 3], [0, 0, 1, 0, 0, 1, 0, 0, 1]),
            'Daily_Phone_Usage_Hours': 5, 'Daily_Walking_Running_Hours': 1.2,
            'Focus_Score_Video': 3, 'Daily_Coffee_Tea_Consumption': 0,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 1,
            'anxiety_age': 14, 'Gender': 1, 'Education_Level': 0,
            'Employment_Status': 0, 'anxiety_sleep': 7, 'Physical_Activity_Hrs': 2,
            'Social_Support_Score': 6, 'Depression_Score': 5, 'Stress_Level': 5,
            'Family_History_Mental_Illness': 0, 'Chronic_Illnesses': 0,
            'Therapy': 0, 'Meditation': 0, 'Financial_Stress': 3,
            'Work_Stress': 2, 'Self_Esteem_Score': 5, 'Life_Satisfaction_Score': 5,
            'Loneliness_Score': 4,
        },
    },
    {
        'title': 'Example 8 - Older adult, generally low concern',
        'profile': 'Male, 62, retired, good sleep, active, low questionnaire burden.',
        'payload': {
            **_base_aq([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            'age': 62, 'gender': 1, 'ethnicity': 9, 'jundice': 0, 'austim': 0,
            'contry_of_res': 25, 'used_app_before': 1, 'relation': 0,
            'adhd_age': 62, 'adhd_gender': 1, 'Educational_Level': 2,
            'Family_History': 0, 'Sleep_Hours': 8.5, 'Daily_Activity_Hours': 4,
            **_adhd_q([0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]),
            'Daily_Phone_Usage_Hours': 1, 'Daily_Walking_Running_Hours': 2,
            'Focus_Score_Video': 8, 'Daily_Coffee_Tea_Consumption': 2,
            'Difficulty_Organizing_Tasks': 0, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 0,
            'anxiety_age': 62, 'Gender': 0, 'Education_Level': 2,
            'Employment_Status': 2, 'anxiety_sleep': 8.5, 'Physical_Activity_Hrs': 2.5,
            'Social_Support_Score': 8, 'Depression_Score': 2, 'Stress_Level': 2,
            'Family_History_Mental_Illness': 0, 'Chronic_Illnesses': 1,
            'Therapy': 0, 'Meditation': 1, 'Financial_Stress': 2,
            'Work_Stress': 1, 'Self_Esteem_Score': 8, 'Life_Satisfaction_Score': 8,
            'Loneliness_Score': 2,
        },
    },
    {
        'title': 'Example 9 - High hyperactivity (ADHD-PH profile)',
        'profile': 'Boy, 11, hyperactivity/impulsivity dominant, average inattention.',
        'payload': {
            **_base_aq([0, 1, 0, 0, 0, 0, 0, 1, 0, 0]),
            'age': 11, 'gender': 1, 'ethnicity': 2, 'jundice': 0, 'austim': 0,
            'contry_of_res': 18, 'used_app_before': 0, 'relation': 1,
            'adhd_age': 11, 'adhd_gender': 1, 'Educational_Level': 0,
            'Family_History': 1, 'Sleep_Hours': 8, 'Daily_Activity_Hours': 9,
            **_adhd_q([1, 1, 0, 1, 1, 0, 1, 1, 0], [3, 3, 3, 2, 3, 3, 2, 3, 3]),
            'Daily_Phone_Usage_Hours': 4, 'Daily_Walking_Running_Hours': 2,
            'Focus_Score_Video': 2, 'Daily_Coffee_Tea_Consumption': 0,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 1,
            'anxiety_age': 11, 'Gender': 0, 'Education_Level': 0,
            'Employment_Status': 0, 'anxiety_sleep': 7.5, 'Physical_Activity_Hrs': 4,
            'Social_Support_Score': 7, 'Depression_Score': 3, 'Stress_Level': 3,
            'Family_History_Mental_Illness': 0, 'Chronic_Illnesses': 0,
            'Therapy': 0, 'Meditation': 0, 'Financial_Stress': 2,
            'Work_Stress': 1, 'Self_Esteem_Score': 6, 'Life_Satisfaction_Score': 7,
            'Loneliness_Score': 2,
        },
    },
    {
        'title': 'Example 10 - Combined ASD + anxiety presentation',
        'profile': 'Adult, 27, high AQ score with co-occurring stress and low wellbeing scores.',
        'payload': {
            **_base_aq([1, 1, 1, 1, 1, 0, 1, 1, 1, 0]),
            'age': 27, 'gender': 1, 'ethnicity': 7, 'jundice': 0, 'austim': 1,
            'contry_of_res': 30, 'used_app_before': 0, 'relation': 0,
            'adhd_age': 27, 'adhd_gender': 1, 'Educational_Level': 2,
            'Family_History': 1, 'Sleep_Hours': 5.5, 'Daily_Activity_Hours': 3,
            **_adhd_q([2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 1, 1, 1, 1]),
            'Daily_Phone_Usage_Hours': 3, 'Daily_Walking_Running_Hours': 0.6,
            'Focus_Score_Video': 3, 'Daily_Coffee_Tea_Consumption': 2,
            'Difficulty_Organizing_Tasks': 1, 'Learning_Difficulties': 0,
            'Anxiety_Depression_Levels': 2,
            'anxiety_age': 27, 'Gender': 0, 'Education_Level': 2,
            'Employment_Status': 1, 'anxiety_sleep': 5.5, 'Physical_Activity_Hrs': 0.7,
            'Social_Support_Score': 3, 'Depression_Score': 12, 'Stress_Level': 8,
            'Family_History_Mental_Illness': 1, 'Chronic_Illnesses': 0,
            'Therapy': 1, 'Meditation': 0, 'Financial_Stress': 7,
            'Work_Stress': 8, 'Self_Esteem_Score': 3, 'Life_Satisfaction_Score': 3,
            'Loneliness_Score': 7,
        },
    },
]


def run_prediction(payload):
    builders = {
        'autism': _build_autism_features,
        'adhd': _build_adhd_features,
        'anxiety': _build_anxiety_features,
        'id': _build_id_features,
    }
    results = {}
    errors = {}
    for key, builder in builders.items():
        cm = MODELS[key]
        if not cm.loaded:
            errors[key] = f'{cm.label} model not trained.'
            continue
        features, err = builder(payload)
        if err:
            errors[key] = '; '.join(err) if isinstance(err, list) else str(err)
            continue
        results[key] = _format_prediction(key, cm, features)
    summary = {
        'total_screened': len(results),
        'flags': [r['condition'] for r in results.values() if r['prediction'] == 1],
        'high_risk': [r['condition'] for r in results.values() if r['risk_level'] == 'High'],
    }
    return {'predictions': results, 'summary': summary, 'errors': errors}


def _pdf_text(pdf, text, h=6):
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, h, text)


def build_examples_pdf(cases, out_path):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 20)
    pdf.cell(0, 14, 'NeuroScreen - 10 Example Screening Reports', ln=True)
    pdf.set_font('Helvetica', '', 11)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(6)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 8, 'Contents', ln=True)
    pdf.set_font('Helvetica', '', 10)
    for i, case in enumerate(cases, start=1):
        _pdf_text(pdf, f"{i}. {case['title']}")
    pdf.ln(4)
    _pdf_text(
        pdf,
        'Each example runs all four ML models (Autism, ADHD, Anxiety, ID) using the '
        'same pipeline as the web application. Results below are illustrative screening '
        'outputs, not clinical diagnoses.',
        h=5,
    )

    for case in cases:
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, case['title'], ln=True)
        pdf.set_font('Helvetica', 'I', 10)
        pdf.set_text_color(80, 80, 80)
        _pdf_text(pdf, case['profile'], h=5)
        pdf.ln(3)
        pdf.set_text_color(0, 0, 0)

        data = case['result']
        summary = data.get('summary', {})
        pdf.set_font('Helvetica', 'B', 11)
        pdf.cell(0, 8, 'Summary', ln=True)
        pdf.set_font('Helvetica', '', 10)
        flags = summary.get('flags') or []
        high = summary.get('high_risk') or []
        _pdf_text(pdf, f"Conditions screened: {summary.get('total_screened', 0)}")
        _pdf_text(pdf, 'Positive indicators: ' + (', '.join(flags) if flags else 'None'))
        _pdf_text(pdf, 'High risk: ' + (', '.join(high) if high else 'None'))
        pdf.ln(3)

        pdf.set_font('Helvetica', 'B', 11)
        pdf.cell(0, 8, 'Detailed Results', ln=True)
        pdf.set_font('Helvetica', '', 10)
        preds = data.get('predictions', {})
        for key in ORDER:
            if key not in preds:
                continue
            r = preds[key]
            prob = r.get('probability', {})
            title = CONDITION_TITLES.get(key, r.get('condition', key))
            _pdf_text(
                pdf,
                f"- {title}: {r.get('label', '-')}; "
                f"Risk={r.get('risk_level', '-')}; "
                f"Positive={prob.get('positive', '-')}% / "
                f"Negative={prob.get('negative', '-')}%",
            )

        pdf.ln(2)
        pdf.set_font('Helvetica', 'B', 11)
        pdf.cell(0, 8, 'Models Used', ln=True)
        pdf.set_font('Helvetica', '', 10)
        for key in ORDER:
            if key not in preds:
                continue
            r = preds[key]
            _pdf_text(pdf, f"- {CONDITION_TITLES.get(key, key)}: {r.get('model_hint', '-')}")

        errors = data.get('errors') or {}
        if errors:
            pdf.ln(2)
            pdf.set_font('Helvetica', 'B', 11)
            pdf.cell(0, 8, 'Warnings', ln=True)
            pdf.set_font('Helvetica', '', 10)
            for key, msg in errors.items():
                _pdf_text(pdf, f"- {key}: {msg}")

    pdf.add_page()
    pdf.set_font('Helvetica', 'I', 9)
    pdf.set_text_color(100, 100, 100)
    _pdf_text(
        pdf,
        'Disclaimer: NeuroScreen supports educational screening only. It is not a medical '
        'device and does not replace professional diagnosis. All example cases are synthetic '
        'profiles for demonstration. Interpret outputs with a qualified clinician.',
        h=5,
    )

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    pdf.output(out_path)
    return out_path


def main():
    cases = []
    for ex in EXAMPLES:
        result = run_prediction(ex['payload'])
        cases.append({**ex, 'result': result})
        flags = result['summary'].get('flags') or ['none']
        print(f"{ex['title']}: flags={', '.join(flags)}")

    out_path = os.path.join('reports', 'neuroscreen_10_examples.pdf')
    build_examples_pdf(cases, out_path)
    print(f"\n[INFO] PDF saved → {os.path.abspath(out_path)}")


if __name__ == '__main__':
    main()
