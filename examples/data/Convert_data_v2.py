"""
Convert processed NPY PET-CT data to MedM-VL training format.
Handles paired CT/PET volumes with regional reports.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Configuration matching preprocessing
PART_MAPPING = {
    "head_neck": "Đầu - cổ",
    "chest": "Lồng ngực", 
    "abdomen_pelvis": "Ổ bụng - khung chậu"
}

# Region names in English for prompt
REGION_NAMES_EN = {
    "head_neck": "head and neck",
    "chest": "chest",
    "abdomen_pelvis": "abdomen and pelvis"
}


def load_npy_volume(npy_path: Path) -> np.ndarray:
    """Load and validate NPY volume."""
    if not npy_path.exists():
        raise FileNotFoundError(f"NPY file not found: {npy_path}")
    
    volume = np.load(npy_path)
    logger.debug(f"Loaded {npy_path.name}: shape={volume.shape}, dtype={volume.dtype}")
    return volume


def extract_description_only(report_data: Dict, section_name: str) -> str:
    """
    Extract only the description text from report.
    
    Args:
        report_data: Full report JSON
        section_name: Section key (e.g., "Đầu - cổ")
    
    Returns:
        Description text only
    """
    descriptions = report_data.get("Mô tả hình ảnh", {})
    description = descriptions.get(section_name, "")
    
    # Clean up the description
    description = description.strip()
    
    if not description:
        logger.warning(f"Empty description for section: {section_name}")
        
    return description


def build_prompt(patient_data: Dict, region_name_en: str) -> str:
    """
    Build unified prompt for CT imaging description.
    
    Args:
        patient_data: Patient information from report JSON
        region_name_en: Region name in English (e.g., "head and neck")
        
    Returns:
        Formatted prompt string
    """
    clinical_history = patient_data.get("Bệnh sử lâm sàng", "N/A")
    indication = patient_data.get("Chỉ định", "N/A")
    
    prompt = f"""**Patient Information:**
- Clinical History: {clinical_history}
- Indication for Examination: {indication}

**Role:** You are an expert AI assistant specializing in radiology.

**Task:** Generate a comprehensive, structured clinical report based on the provided patient information and 3D CT imaging findings. Describe the imaging findings for the {region_name_en} region in detail. Your response must be in Vietnamese language."""
    
    return prompt


def process_patient_region(
    patient_dir: Path,
    part_name: str,
    relative_to: Path
) -> Dict | None:
    """
    Process one region (part) for a patient.
    
    Args:
        patient_dir: Patient directory (e.g., NPY_DATA/U lympho/patient_1)
        part_name: Region name (head_neck, chest, abdomen_pelvis)
        relative_to: Base directory for relative paths
        
    Returns:
        Conversation dict or None if files missing
    """
    image_dir = patient_dir / "image"
    report_dir = patient_dir / "report"
    
    # Only need CT file (model trained on CT only)
    ct_file = image_dir / f"ct_{part_name}.npy"
    report_file = report_dir / f"{part_name}.json"
    
    if not all([ct_file.exists(), report_file.exists()]):
        logger.warning(f"Missing files for {patient_dir.name}/{part_name}")
        return None
    
    # Load and validate CT volume
    try:
        ct_volume = load_npy_volume(ct_file)
        logger.debug(f"CT volume shape: {ct_volume.shape}")
            
    except Exception as e:
        logger.error(f"Failed to load CT volume for {patient_dir.name}/{part_name}: {e}")
        return None
    
    # Load report
    try:
        with report_file.open('r', encoding='utf-8') as f:
            report_data = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load report {report_file}: {e}")
        return None
    
    # Extract description only
    section_name = PART_MAPPING[part_name]
    description = extract_description_only(report_data, section_name)
    
    if not description:
        return None
    
    # Build unified prompt with patient info
    region_name_en = REGION_NAMES_EN[part_name]
    prompt = build_prompt(report_data, region_name_en)
    
    # Create relative path for model (only CT)
    ct_rel_path = str(ct_file.relative_to(relative_to))
    
    # Build conversation in MedM-VL format
    conversation = {
        "id": f"{patient_dir.name}_{part_name}",
        "image3d": [ct_rel_path],  # Only CT image
        "conversations": [
            {
                "from": "human",
                "value": f"<image3d>\n{prompt}"
            },
            {
                "from": "gpt",
                "value": description
            }
        ]
    }
    
    return conversation


def process_patient(
    patient_dir: Path,
    parts: List[str],
    relative_to: Path
) -> List[Dict]:
    """
    Process all regions for one patient.
    
    Args:
        patient_dir: Patient directory
        parts: List of part names to process
        relative_to: Base directory for relative paths
        
    Returns:
        List of conversation dicts
    """
    conversations = []
    
    for part_name in parts:
        conv = process_patient_region(patient_dir, part_name, relative_to)
        if conv:
            conversations.append(conv)
            
    return conversations


def convert_dataset(
    npy_data_dir: Path,
    output_json: Path,
    categories: List[str] = None,
    parts: List[str] = None
) -> Dict:
    """
    Convert entire NPY dataset to MedM-VL format.
    
    Args:
        npy_data_dir: Root directory (NPY_DATA)
        output_json: Output JSON path
        categories: List of categories to process (None = all)
        parts: List of parts to process (None = all)
        
    Returns:
        Statistics dict
    """
    npy_data_dir = Path(npy_data_dir)
    output_json = Path(output_json)
    
    if parts is None:
        parts = list(PART_MAPPING.keys())
    
    # Find all patient directories
    if categories is None:
        categories = [d.name for d in npy_data_dir.iterdir() if d.is_dir()]
    
    all_conversations = []
    stats = {
        "total_patients": 0,
        "total_conversations": 0,
        "by_category": {},
        "by_part": {part: 0 for part in parts}
    }
    
    logger.info(f"Processing categories: {categories}")
    logger.info(f"Processing parts: {parts}")
    
    for category in categories:
        category_dir = npy_data_dir / category
        if not category_dir.is_dir():
            logger.warning(f"Category directory not found: {category_dir}")
            continue
            
        patient_dirs = sorted([d for d in category_dir.iterdir() if d.is_dir()])
        logger.info(f"Found {len(patient_dirs)} patients in {category}")
        
        category_count = 0
        
        for patient_dir in tqdm(patient_dirs, desc=f"Processing {category}"):
            patient_convs = process_patient(patient_dir, parts, npy_data_dir)
            
            if patient_convs:
                all_conversations.extend(patient_convs)
                stats["total_patients"] += 1
                category_count += len(patient_convs)
                
                # Update part statistics
                for conv in patient_convs:
                    part_name = conv["id"].split("_")[-1]
                    if part_name in stats["by_part"]:
                        stats["by_part"][part_name] += 1
        
        stats["by_category"][category] = category_count
    
    stats["total_conversations"] = len(all_conversations)
    
    # Save output
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open('w', encoding='utf-8') as f:
        json.dump(all_conversations, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved {len(all_conversations)} conversations to {output_json}")
    logger.info(f"Statistics: {json.dumps(stats, indent=2)}")
    
    return stats


def split_train_val(
    conversations: List[Dict],
    val_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Split conversations into train/val sets."""
    import random
    random.seed(random_seed)
    
    shuffled = conversations.copy()
    random.shuffle(shuffled)
    
    split_idx = int(len(shuffled) * (1 - val_ratio))
    return shuffled[:split_idx], shuffled[split_idx:]


def main():
    """Main conversion script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert NPY CT data to MedM-VL format")
    parser.add_argument(
        "--npy_data_dir",
        type=Path,
        default=Path("NPY_DATA"),
        help="Root directory containing processed NPY data"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("MedM-VL/examples/data"),
        help="Output directory for JSON files"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Validation split ratio"
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Specific categories to process (default: all)"
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=list(PART_MAPPING.keys()),
        default=None,
        help="Specific parts to process (default: all)"
    )
    
    args = parser.parse_args()
    
    # Convert full dataset
    logger.info("Converting dataset...")
    stats = convert_dataset(
        npy_data_dir=args.npy_data_dir,
        output_json=args.output_dir / "petct_all.json",
        categories=args.categories,
        parts=args.parts
    )
    
    # Load and split
    logger.info("Creating train/val split...")
    with (args.output_dir / "petct_all.json").open('r', encoding='utf-8') as f:
        all_conversations = json.load(f)
    
    train_convs, val_convs = split_train_val(all_conversations, args.val_ratio)
    
    # Save splits
    train_path = args.output_dir / "petct_train.json"
    val_path = args.output_dir / "petct_val.json"
    
    with train_path.open('w', encoding='utf-8') as f:
        json.dump(train_convs, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(train_convs)} training samples to {train_path}")
    
    with val_path.open('w', encoding='utf-8') as f:
        json.dump(val_convs, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(val_convs)} validation samples to {val_path}")
    
    logger.info("Conversion complete!")


if __name__ == "__main__":
    main()