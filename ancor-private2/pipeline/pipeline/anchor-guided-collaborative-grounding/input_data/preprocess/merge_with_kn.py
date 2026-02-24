import json
import argparse
# 파일 경로
file_a =  "OFAVE_to_OFAREC_fmnerg_qwen257b_pred_with_text.jsonl"  # A 예측
file_b = "/home/minjik9/vis_qwen/Qwen2.5-7B-Instruct/results/fmnerg/qwen5_7b_filtered_pred_7265.jsonl"  # B 지식 있는 거
output_file = "OFAVE_to_OFAREC_fmnerg_qwen257b_pred_with_text.jsonl"


# JSONL 로드 함수
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

data_a = load_jsonl(file_a)  # 리스트
data_b = load_jsonl(file_b)  # 리스트

# B의 엔티티들을 매핑 (image, text, type 기준)
b_entities_map = {}
for sample in data_b:
    image = sample.get("image")
    for ent in sample.get("entities", []):
        key = (image, ent.get("text"), ent.get("type"))
        b_entities_map[key] = {
            "entity_knowledge": ent.get("entity_knowledge", ""),
            "visual_knowledge": ent.get("visual_knowledge", "")
        }

# A의 엔티티 업데이트
for sample in data_a:
    # image = sample.get("image")
    image = sample.get("image").split(".jpg")[0]
    for ent in sample.get("entities", []):
        # pred_label을 숫자로 변환 (문자열이면 int로 바꿔주기)
        if "pred_label" in ent and isinstance(ent["pred_label"], str):
            try:
                ent["pred_label"] = int(ent["pred_label"])
            except ValueError:
                pass  # 혹시 숫자로 변환 불가하면 그대로 둠

        # knowledge 병합
        key = (image, ent.get("text"), ent.get("type"))
        if key in b_entities_map:
            ent.update(b_entities_map[key])
        else:
            print(f"⚠️ 경고: 일치하는 엔티티 없음 - {key}")
# 결과를 JSONL로 저장
with open(output_file, "w", encoding="utf-8") as f:
    for sample in data_a:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")


print(f"Updated file saved as {output_file}")
