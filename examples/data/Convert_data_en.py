#!/usr/bin/env python3
import json
from pathlib import Path
from typing import Union, List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

# --- Lớp Dịch Thuật ---
class Translator:
    """
    Một lớp bao bọc để tải và sử dụng model dịch thuật từ Hugging Face.
    """
    def __init__(self, model_name: str, device: str = 'cuda'):
        print(f" Đang tải model dịch thuật: {model_name}...")
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f" Sử dụng thiết bị: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="vi_VN")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        print(" Tải model dịch thuật thành công.")

    def translate(self, texts: List[str], batch_size: int = 8) -> List[str]:
        """
        Dịch một danh sách các câu từ tiếng Việt sang tiếng Anh theo batch.
        """
        translations = []
        print(f" Bắt đầu dịch {len(texts)} đoạn văn bản...")
        for i in tqdm(range(0, len(texts), batch_size), desc="Translating"):
            batch = texts[i:i + batch_size]
            input_ids = self.tokenizer(batch, return_tensors="pt", padding=True).input_ids.to(self.device)
            
            output_ids = self.model.generate(
                input_ids,
                decoder_start_token_id=self.tokenizer.lang_code_to_id["en_XX"],
                num_return_sequences=1,
                num_beams=5,
                early_stopping=True,
                max_length=512 # Tăng max_length để dịch các đoạn dài
            )
            
            translated_batch = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            translations.extend(translated_batch)
            
        print(" Dịch thuật hoàn tất.")
        return translations

# --- Hàm xử lý dữ liệu ---

def format_roi_description_en(roi_id: str, roi_data: dict) -> str:
    """Định dạng mô tả ROI đã được dịch sang tiếng Anh."""
    desc = roi_data["structured_description"]
    
    details = []
    if desc.get("lesion_type") and desc["lesion_type"] not in ["physiological", "0", "N/A"]:
        details.append(f"Lesion type: {desc['lesion_type']}")
    if desc.get("size") and desc["size"] not in ["0", "N/A"]:
        details.append(f"Size: {desc['size']}")
    if desc.get("suv_max") and desc["suv_max"] not in ["0", "N/A"]:
        details.append(f"SUVmax: {desc['suv_max']}")
    if desc.get("further_examination") and desc["further_examination"] not in ["0", "N/A"]:
        details.append(f"Further examination recommended: {desc['further_examination']}")
        
    details_str = "; ".join(details)
    
    return f"- ROI (ID: {roi_id}) in the '{desc['anatomic_region']}': {details_str if details else 'This is a region of normal physiological uptake.'}"

def create_finetune_data_en(
    patient_report_path: Path,
    mapping_path: Path,
    annotated_ct_path: str,
    output_path: Path,
    translator: Translator,
    num_duplicates: int = 10
):
    print(" Bắt đầu quá trình chuyển đổi và dịch dữ liệu...")

    with open(patient_report_path, 'r', encoding='utf-8') as f:
        patient_data_vi = json.load(f)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping_data_vi = json.load(f)

    # 1. Thu thập tất cả văn bản tiếng Việt cần dịch
    texts_to_translate = set()
    
    # Từ patient_report.json
    texts_to_translate.add(patient_data_vi.get("Bệnh sử lâm sàng", ""))
    texts_to_translate.add(patient_data_vi.get("Chỉ định", ""))
    texts_to_translate.add(patient_data_vi.get("Nhận định kết quả", ""))
    for key, value in patient_data_vi.get("Mô tả hình ảnh", {}).items():
        texts_to_translate.add(value)
        
    # Từ mapping.json
    for roi_id, roi_info in mapping_data_vi.items():
        desc = roi_info["structured_description"]
        texts_to_translate.add(desc.get("anatomic_region", ""))
        texts_to_translate.add(desc.get("lesion_type", ""))
        texts_to_translate.add(desc.get("further_examination", ""))

    # Lọc bỏ các chuỗi rỗng
    texts_to_translate = sorted([text for text in texts_to_translate if text and text.strip() not in ["0", "N/A"]])
    
    # 2. Dịch tất cả văn bản
    translated_texts = translator.translate(texts_to_translate)
    translation_map = dict(zip(texts_to_translate, translated_texts))
    translation_map["0"] = "0" # Đảm bảo các giá trị "0" không bị lỗi
    translation_map["N/A"] = "N/A"

    # 3. Xây dựng lại các đối tượng dữ liệu bằng tiếng Anh
    patient_data_en = {
        "Clinical History": translation_map.get(patient_data_vi.get("Bệnh sử lâm sàng")),
        "Indication": translation_map.get(patient_data_vi.get("Chỉ định")),
        "Interpretation of Results": translation_map.get(patient_data_vi.get("Nhận định kết quả")),
        "Imaging Description": {
            "Head - Neck": translation_map.get(patient_data_vi["Mô tả hình ảnh"].get("Đầu - cổ")),
            "Thorax": translation_map.get(patient_data_vi["Mô tả hình ảnh"].get("Lồng ngực")),
            "Abdomen - Pelvis": translation_map.get(patient_data_vi["Mô tả hình ảnh"].get("Ổ bụng - khung chậu")),
            "Musculoskeletal system": translation_map.get(patient_data_vi["Mô tả hình ảnh"].get("Hệ cơ - xương"))
        }
    }
    
    mapping_data_en = {}
    for roi_id, roi_info in mapping_data_vi.items():
        desc_vi = roi_info["structured_description"]
        mapping_data_en[roi_id] = {
            "structured_description": {
                "anatomic_region": translation_map.get(desc_vi.get("anatomic_region"), "N/A"),
                "lesion_type": translation_map.get(desc_vi.get("lesion_type"), "N/A"),
                "further_examination": translation_map.get(desc_vi.get("further_examination"), "0"),
                "size": desc_vi.get("size"), # Giữ nguyên không dịch
                "suv_max": desc_vi.get("suv_max") # Giữ nguyên không dịch
            }
        }
        # Chuyển "sinh lý" thành "physiological"
        if desc_vi.get("lesion_type") == "sinh lý":
             mapping_data_en[roi_id]["structured_description"]["lesion_type"] = "physiological"

    # 4. Tạo prompt và ground-truth tiếng Anh
    roi_summary_en = "\n".join([format_roi_description_en(roi_id, roi_info) for roi_id, roi_info in sorted(mapping_data_en.items(), key=lambda item: int(item[0]))])
    
    prompt_template_en = f"""<image3d>
**Role:** You are an expert AI assistant specializing in radiology.
**Task:** Generate a comprehensive, structured clinical report based on the provided patient information and 3D PET/CT imaging findings.

**Patient Information:**
- Clinical History: {patient_data_en["Clinical History"]}
- Indication for Examination: {patient_data_en["Indication"]}

**Summary of Key Findings (ROIs):**
Based on the 3D imaging, the following regions of interest (ROIs) have been identified and analyzed. Each ROI is marked in the 3D volume with a unique identifier.
{roi_summary_en}

**Required Output Format:**
Please generate the report strictly following this structure:
1.  **IMPRESSION / ASSESSMENT**: A concise synthesis and conclusion from the findings.
2.  **FINDINGS**: Detailed descriptions based on the imaging data.
"""

    desc_en = patient_data_en["Imaging Description"]
    full_report_text_en = (
        f"**IMPRESSION / ASSESSMENT:**\n{patient_data_en['Interpretation of Results']}\n\n"
        f"**FINDINGS:**\n"
        f"Head - Neck: {desc_en.get('Head - Neck', 'N/A')}\n"
        f"Thorax: {desc_en.get('Thorax', 'N/A')}\n"
        f"Abdomen - Pelvis: {desc_en.get('Abdomen - Pelvis', 'N/A')}\n"
        f"Musculoskeletal system: {desc_en.get('Musculoskeletal system', 'N/A')}"
    )

    # 5. Tạo cấu trúc dữ liệu cuối cùng và lưu file
    final_data = []
    conversation_data = {
        "id": "patient_89_report_en",
        "image3d": [annotated_ct_path],
        "conversations": [
            {"from": "human", "value": prompt_template_en},
            {"from": "gpt", "value": full_report_text_en}
        ]
    }

    for i in range(num_duplicates):
        import copy
        new_item = copy.deepcopy(conversation_data)
        new_item["id"] = f"patient_89_report_en_{i+1:02d}"
        final_data.append(new_item)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=4, ensure_ascii=False)
    print(f"✓ Chuyển đổi và dịch thuật hoàn tất! Dữ liệu đã được lưu tại: {output_path}")


if __name__ == '__main__':
    # --- CẤU HÌNH ---
    TRANSLATION_MODEL = "vinai/vinai-translate-vi2en"
    
    BASE_DATA_DIR = Path("/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89")
    
    PATIENT_REPORT_PATH = BASE_DATA_DIR / "REPORT/patient_89.json"
    MAPPING_JSON_PATH = BASE_DATA_DIR / "mapping.json"
    
    ANNOTATED_CT_NPY_PATH = "/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89/ct_annotated.npy"
    
    OUTPUT_FINETUNE_DATA_PATH = Path("/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL/examples/data/finetune_data_en.json")

    # Khởi tạo model dịch
    translator = Translator(model_name=TRANSLATION_MODEL)
    
    create_finetune_data_en(
        patient_report_path=PATIENT_REPORT_PATH,
        mapping_path=MAPPING_JSON_PATH,
        annotated_ct_path=ANNOTATED_CT_NPY_PATH,
        output_path=OUTPUT_FINETUNE_DATA_PATH,
        translator=translator
    )