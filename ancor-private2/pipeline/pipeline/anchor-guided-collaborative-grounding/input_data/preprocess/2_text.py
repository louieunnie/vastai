import json

# 파일 경로
json_file ="OFAVE_to_OFAREC_gmner_pred_woCR.jsonl"       # {"image": "...", "entities": [...]}
conll_file = "/home/minjik9/noname3/data/gmner/test.txt"       # IMGID + 토큰들
output_file = "OFAVE_to_OFAREC_gmner_pred_woCR_with_text.jsonl"      # 출력

# 1. 엔티티 JSON 불러오기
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
    if not line:
        continue
    if line.startswith("IMGID:"):
        # 이전 id 저장
        if current_id and tokens:
            id2text[current_id] = " ".join(tokens)
        # 새 id 시작
        current_id = line.split(":")[1]
        tokens = []
    else:
        token, tag = line.split("\t")
        tokens.append(token)

# 마지막 샘플 저장
if current_id and tokens:
    id2text[current_id] = " ".join(tokens)

# 3. 매칭해서 새로운 JSON 만들기
output = []
for sample in entities_data:
    imgid = sample["image"].split(".jpg")[0]  # "475049"
    if imgid in id2text:
        sample["text"] = id2text[imgid]
    else:
        sample["text"] = ""  # 매칭 안 되면 빈 문자열
        print(sample["image"], "매칭 실패")
    output.append(sample)

# 4. 저장 (JSON Lines 형식)
with open(output_file, "w", encoding="utf-8") as f:
    for obj in output:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

print(f"✅ 변환 완료! {output_file} 저장됨.")
