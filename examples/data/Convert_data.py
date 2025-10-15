import json
import os
from pathlib import Path
from typing import Union

def format_roi_description(roi_id: str, roi_data: dict) -> str:
    """Chuyển đổi dữ liệu ROI có cấu trúc thành một chuỗi văn bản dễ đọc."""
    desc = roi_data["structured_description"]
    
    details = []
    if desc.get("lesion_type") and desc["lesion_type"] not in ["0", "N/A", "sinh lý"]:
        details.append(f"Loại tổn thương: {desc['lesion_type']}")
    if desc.get("size") and desc["size"] not in ["0", "N/A"]:
        details.append(f"Kích thước: {desc['size']}")
    if desc.get("suv_max") and desc["suv_max"] not in ["0", "N/A"]:
        details.append(f"SUVmax: {desc['suv_max']}")
    if desc.get("fdg_uptake") and desc["fdg_uptake"] not in ["0", "N/A"]:
        details.append(f"Hấp thụ FDG: {desc['fdg_uptake']}")
    if desc.get("top_3_diseases") and desc["top_3_diseases"] not in ["0", "N/A"]:
        details.append(f"Chẩn đoán phân biệt: {desc['top_3_diseases']}")
    if desc.get("further_examination") and desc["further_examination"] not in ["0", "N/A"]:
        details.append(f"Đề nghị xét nghiệm thêm: {desc['further_examination']}")
        
    details_str = "; ".join(details)
    
    return f"- ROI (ID: {roi_id}) tại vùng '{desc['anatomic_region']}': {details_str if details else 'Đây là vùng hấp thụ sinh lý bình thường.'}"

def create_finetune_data(
    patient_report_path: Path,
    mapping_path: Path,
    annotated_ct_path: Union[Path, str], # Chấp nhận cả Path và string
    output_path: Path,
    num_duplicates: int = 10
):
    """
    Tạo dữ liệu fine-tuning từ các file báo cáo, mapping và ảnh CT.
    """
    print(" Bắt đầu quá trình chuyển đổi dữ liệu...")

    try:
        with open(patient_report_path, 'r', encoding='utf-8') as f:
            patient_data = json.load(f)
        print(f" Tải thành công báo cáo bệnh nhân từ: {patient_report_path}")
        
        with open(mapping_path, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)
        print(f" Tải thành công file mapping từ: {mapping_path}")
    except FileNotFoundError as e:
        print(f" Lỗi: Không tìm thấy file. {e}")
        return
    except json.JSONDecodeError as e:
        print(f" Lỗi: File JSON không hợp lệ. {e}")
        return

    roi_descriptions = []
    sorted_roi_ids = sorted(mapping_data.keys(), key=int)
    for roi_id in sorted_roi_ids:
        roi_info = mapping_data[roi_id]
        formatted_desc = format_roi_description(roi_id, roi_info)
        roi_descriptions.append(formatted_desc)
    
    roi_summary = "\n".join(roi_descriptions)
    print(" Xây dựng xong phần tóm tắt ROI.")

    prompt_template = f"""<image3d>
**Role:** You are an expert AI assistant specializing in radiology.
**Task:** Generate a comprehensive, structured clinical report based on the provided patient information and 3D PET/CT imaging findings.

**Patient Information:**
- Clinical History: {patient_data.get("Bệnh sử lâm sàng", "N/A")}
- Indication for Examination: {patient_data.get("Chỉ định", "N/A")}

**Summary of Key Findings (ROIs):**
Based on the 3D imaging, the following regions of interest (ROIs) have been identified and analyzed. Each ROI is marked in the 3D volume with a unique identifier.
{roi_summary}

**Required Output Format:**
Please generate the report strictly following this structure:
1.  **PATIENT SUMMARY / REPORT**: A brief overview of the patient's context.
2.  **FINDINGS**: Detailed descriptions based on the imaging data.
3.  **IMPRESSION / ASSESSMENT**: A concise synthesis and conclusion from the findings.
4.  **RECOMMENDATIONS**: Suggested next steps and follow-up actions.
"""
    print(" Xây dựng xong prompt hoàn chỉnh.")
    
    imaging_description = patient_data.get("Mô tả hình ảnh", {})
    full_report_text = (
        f"**NHẬN ĐỊNH KẾT QUẢ:**\n{patient_data.get('Nhận định kết quả', 'N/A')}\n\n"
        f"**MÔ TẢ HÌNH ẢNH:**\n"
        f"Đầu - cổ: {imaging_description.get('Đầu - cổ', 'N/A')}\n"
        f"Lồng ngực: {imaging_description.get('Lồng ngực', 'N/A')}\n"
        f"Ổ bụng - khung chậu: {imaging_description.get('Ổ bụng - khung chậu', 'N/A')}\n"
        f"Hệ cơ - xương: {imaging_description.get('Hệ cơ - xương', 'N/A')}"
    )
    print(" Xây dựng xong câu trả lời ground-truth.")

    final_data = []
    conversation_data = {
        "id": "patient_89_report",
        # ===================================================================
        # SỬA LỖI TẠI ĐÂY: Chuyển đổi đường dẫn thành string bằng str()
        # ===================================================================
        "image3d": [str(annotated_ct_path)],
        "conversations": [
            {"from": "human", "value": prompt_template},
            {"from": "gpt", "value": full_report_text}
        ]
    }

    for i in range(num_duplicates):
        # Tạo bản sao sâu để tránh các đối tượng con bị tham chiếu chéo
        import copy
        new_item = copy.deepcopy(conversation_data)
        new_item["id"] = f"patient_89_report_{i+1:02d}"
        final_data.append(new_item)
    print(f" Đã tạo và nhân bản dữ liệu {num_duplicates} lần.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=4, ensure_ascii=False)
    print(f"✓ Chuyển đổi hoàn tất! Dữ liệu đã được lưu tại: {output_path}")


if __name__ == '__main__':
    # --- CẤU HÌNH ĐƯỜNG DẪN ---
    # Thay đổi các đường dẫn này để trỏ đến dữ liệu của bạn
    BASE_DATA_DIR = Path("/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/3DSlicer/data/patient_89")
    
    PATIENT_REPORT_PATH = BASE_DATA_DIR / "REPORT/patient_89.json"
    MAPPING_JSON_PATH = BASE_DATA_DIR / "mapping.json" # Giả sử file mapping.json nằm trong thư mục output của verify_v2.py
    
    ANNOTATED_CT_NPY_PATH = BASE_DATA_DIR / "ct_annotated.npy" 
    
    OUTPUT_FINETUNE_DATA_PATH = Path("/mnt/disk1/SonDinh/SonDinh/Baseline_DICE/MedM-VL/examples/data/finetune_data.json") # Lưu file output ở thư mục hiện tại

    create_finetune_data(
        patient_report_path=PATIENT_REPORT_PATH,
        mapping_path=MAPPING_JSON_PATH,
        annotated_ct_path=ANNOTATED_CT_NPY_PATH,
        output_path=OUTPUT_FINETUNE_DATA_PATH
    )