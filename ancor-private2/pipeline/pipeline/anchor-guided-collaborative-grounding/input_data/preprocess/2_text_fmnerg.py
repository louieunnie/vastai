import json
import argpase
# 파일 경로
json_file = "OFAVE_to_OFAREC_fmnerg_qwen257b_pred.jsonl"       # {"image": "...", "entities": [...]}
conll_file = "/home/minjik9/ANCHOR/data/fmnerg/test.txt"       # IMGID + 토큰들
output_file = "OFAVE_to_OFAREC_fmnerg_qwen257b_pred_with_text.jsonl"      # 출력 (덮어쓰기 방지)

with open(json_file, "r", encoding="utf-8") as f:
    entities_data = [json.loads(line) for line in f]

# 2. CONLL 파일 읽어서 {imgid: text} 딕셔너리 만들기
id2text = {}
with open(conll_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

current_id = None
tokens = []

for line in lines:
    line = line.strip()

    # 빈 줄 스킵
    if not line:
        continue

    # IMGID 라인 처리
    if line.startswith("IMGID:"):
        # 이전 ID 저장
        if current_id and tokens:
            id2text[current_id] = " ".join(tokens)

        # 새 ID 시작
        current_id = line.split("IMGID:")[1].strip()
        tokens = []
        continue

    # ------------------------------
    # 3컬럼 구조 처리 (token, coarse, fine)
    # ------------------------------
    parts = line.split("\t")

    if len(parts) < 3:
        # 예외: 잘못된 라인
        print(f"⚠️ 잘못된 형식의 CONLL 라인 스킵: {line}")
        continue

    token = parts[0]       # column 0
    # coarse = parts[1]    # column 1 (사용 안함)
    # fine   = parts[2]    # column 2 (사용 안함)

    tokens.append(token)

# 마지막 샘플 저장
if current_id and tokens:
    id2text[current_id] = " ".join(tokens)

# 3. 매칭해서 새로운 JSON 만들기
output = []
for sample in entities_data:
    imgid = sample["image"].split(".jpg")[0]

    if imgid in id2text:
        sample["text"] = id2text[imgid]
    else:
        sample["text"] = ""
        print(f"❌ 매칭 실패: {sample['image']}")

    output.append(sample)

# 4. 저장 (JSON Lines 형식)
with open(output_file, "w", encoding="utf-8") as f:
    for obj in output:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

print(f"✅ 변환 완료! 결과 저장: {output_file}")
