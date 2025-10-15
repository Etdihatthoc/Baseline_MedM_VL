
import json
from pathlib import Path
import argparse
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --- Cấu hình logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# --- Lớp Dịch Thuật ---
class Translator:
    """A wrapper for the VinAI translation model."""
    def __init__(self, model_name="vinai/vinai-translate-vi2en"):
        logger.info(f"Loading translation model: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        logger.info(f"Translation model loaded on device: {self.device}")

    def translate(self, text: str) -> str:
        """Translates a single string from Vietnamese to English."""
        if not text or text == "0" or text == "N/A":
            return text
        try:
            input_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
            output_ids = self.model.generate(
                input_ids,
                max_length=512,
                num_beams=5,
                early_stopping=True
            )
            return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        except Exception as e:
            logger.error(f"Translation failed for text: '{text}'. Error: {e}")
            return text # Trả về văn bản gốc nếu có lỗi

def format_roi_description(structured_desc: dict) -> str:
    """
    Formats the structured ROI description into a human-readable English string.
    """
    region = structured_desc.get("anatomic_region", "N/A")
    lesion = structured_desc.get("lesion_type", "N/A")
    size = structured_desc.get("size", "N/A")
    suv = structured_desc.get("suv_max", "N/A")
    density = structured_desc.get("density", "N/A")
    morphology = structured_desc.get("morphology", "N/A")
    uptake = structured_desc.get("fdg_uptake", "N/A")
    diseases = structured_desc.get("top_3_diseases", "N/A")
    exam = structured_desc.get("further_examination", "N/A")
    note = structured_desc.get("note", "")

    if suv == "0" and diseases == "0":
        return f"- {region}: {lesion}. {note}"
    
    finding_str = f"- {region}: A {lesion} is observed with a size of {size}. "
    details = []
    if suv != "0": details.append(f"SUVmax is {suv}")
    if density != "0": details.append(f"density is {density}")
    if morphology != "0": details.append(f"morphology is {morphology}")
    if uptake != "0": details.append(f"FDG uptake is {uptake}")
    
    finding_str += ", ".join(details) + ". "
    
    if diseases != "0": finding_str += f"Possible diseases include: {diseases}. "
    if exam != "0": finding_str += f"Recommended further examination: {exam}. "
    if note: finding_str += f"Note: {note}"
    
    return finding_str.strip()

def create_human_prompt(patient_report: dict, roi_mappings: dict) -> str:
    """
    Builds the detailed 'human' prompt in English.
    """
    patient_summary = (
        f"**Patient Summary:**\n"
        f"- Name: {patient_report.get('Name', 'N/A')}\n"
        f"- Year of birth: {patient_report.get('Year of birth', 'N/A')}\n"
        f"- Gender: {patient_report.get('Gender', 'N/A')}\n"
        f"- Examination date: {patient_report.get('Examination date', 'N/A')}\n"
        f"- Indication: {patient_report.get('Indication', 'N/A')}\n"
        f"- Clinical history: {patient_report.get('Clinical history', 'N/A')}"
    )

    findings_list = [format_roi_description(roi_data["structured_description"]) for _, roi_data in sorted(roi_mappings.items())]
    findings_section = "**Findings (per ROI):**\n" + "\n".join(findings_list)

    task_instruction = (
        "\n\n**Task:**\n"
        "Based on the patient summary and the detailed ROI findings above, "
        "please generate a comprehensive, structured, clinician-style radiology report. "
        "The report must include:\n"
        "1. A detailed description of findings organized by anatomical regions (Head-Neck, Thorax, etc.).\n"
        "2. A final 'Impression/Assessment' summarizing the most critical findings.\n"
        "3. Clear 'Recommendations' for next steps."
    )

    human_prompt = f"<image>\n{patient_summary}\n\n{findings_section}\n{task_instruction}"
    return human_prompt

def create_gpt_answer(patient_report: dict) -> str:
    """
    Builds the ground-truth 'gpt' answer in English.
    """
    impression = patient_report.get("Interpretation of results", "N/A")
    
    imaging_desc_parts = [f"**{region}:** {desc}" for region, desc in patient_report.get("Imaging description", {}).items()]
    full_imaging_desc = "\n".join(imaging_desc_parts)
    
    gpt_answer = (
        f"**Imaging Description:**\n{full_imaging_desc}\n\n"
        f"**Impression/Assessment:**\n{impression}"
    )
    return gpt_answer

def main(args):
    translator = Translator()
    
    # Đọc file mapping và dịch
    logger.info(f"Reading and translating mapping data from: {args.mapping_file}")
    with open(args.mapping_file, 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)
    
    translated_mapping_data = {}
    for roi_id, roi_data in mapping_data.items():
        translated_desc = {}
        for key, value in roi_data["structured_description"].items():
            translated_desc[key] = translator.translate(value)
        translated_mapping_data[roi_id] = {
            "source_file": roi_data["source_file"],
            "structured_description": translated_desc
        }
    
    # Đọc report và dịch
    logger.info(f"Reading and translating patient report from: {args.report_file}")
    with open(args.report_file, 'r', encoding='utf-8') as f:
        patient_report_data = json.load(f)

    translated_report = {
        "Name": patient_report_data.get("Họ tên", "N/A"),
        "Year of birth": patient_report_data.get("Năm sinh", "N/A"),
        "Gender": translator.translate(patient_report_data.get("Giới tính", "N/A")),
        "Examination date": patient_report_data.get("Ngày xét nghiệm", "N/A"),
        "Indication": translator.translate(patient_report_data.get("Chỉ định", "N/A")),
        "Clinical history": translator.translate(patient_report_data.get("Bệnh sử lâm sàng", "N/A")),
        "Interpretation of results": translator.translate(patient_report_data.get("Nhận định kết quả", "N/A")),
        "Imaging description": {k: translator.translate(v) for k, v in patient_report_data.get("Mô tả hình ảnh", {}).items()}
    }

    # Tạo prompt và câu trả lời bằng dữ liệu đã dịch
    logger.info("Generating conversational data in English...")
    human_prompt = create_human_prompt(translated_report, translated_mapping_data)
    gpt_answer = create_gpt_answer(translated_report)

    conversation_sample = {
        "id": "patient_89_report_en_0",
        "image": Path(args.nii_gz_file).name,
        "conversations": [
            {"from": "human", "value": human_prompt},
            {"from": "gpt", "value": gpt_answer}
        ]
    }

    final_dataset = [conversation_sample.copy() for _ in range(args.num_duplicates)]
    for i in range(args.num_duplicates):
        final_dataset[i]["id"] = f"patient_89_report_en_{i}"
    
    logger.info(f"Duplicated data {args.num_duplicates} times.")
    
    # Lưu file JSON cuối cùng
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=4, ensure_ascii=False)
        
    logger.info(f"Successfully converted and saved English data to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert and translate data to CT-Chat fine-tuning format.")
    parser.add_argument("--nii_gz_file", type=str, required=True, help="Path to the annotated .nii.gz file.")
    parser.add_argument("--mapping_file", type=str, required=True, help="Path to the mapping.json file.")
    parser.add_argument("--report_file", type=str, required=True, help="Path to the ground-truth patient report JSON file.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the output CT-Chat formatted JSON file.")
    parser.add_argument("--num_duplicates", type=int, default=10, help="Number of times to duplicate the data entry.")
    
    args = parser.parse_args()
    main(args)
"""
python /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL/examples/data/Convert_data_en_CT_Chat.py \
    --nii_gz_file /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89/output_niigz/ct_annotated.nii.gz \
    --mapping_file /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89/output_niigz/mapping.json \
    --report_file /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89/REPORT/patient_89.json \
    --output_file /mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89/output_niigz/ctchat_finetune_data_en.json \
    --num_duplicates 10
    """