import pandas as pd
import requests
import json
import numpy as np
from rapidfuzz import fuzz
from numpy.linalg import norm
from sentence_transformers import SentenceTransformer
import googlemaps
import re

API_KEY = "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"
url = "https://openrouter.ai/api/v1/chat/completions"
headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

GOOGLE_API_KEY = "AIzaSyBspNpJs-VUTRFbnSjX22SefWXX5vnnWkg"

LLMmodel = "openai/gpt-4o-mini"

model = SentenceTransformer("BAAI/bge-small-zh")

df = pd.read_csv("data/cleaned_restaurants.csv")
E = np.load("data/embeddings.npy")

DF = df

# 我想找三個高雄市區的素食餐廳
# 我想找四個高雄市區的清真餐廳
# 能上網幫我搜尋更多嗎
# 這些餐廳的評價怎麼樣呢？

def main():
    text = "您需要尋找什麼樣的餐廳？"
    print(text)
    chat_history = f"小助手：{text}\n"
    while True:
        user_input = input()
        chat_history += f"使用者：{user_input}\n"
        text, json_block = Chat(chat_history, user_input)
        print(text)
        if  not json_block is None:
            print("展開清單"+json_block)
        chat_history += f"小助手：{text}\n"


def Chat(chat_history: str, last: str):
    prompt = f"""
    
    你是一個智能助手，根據對話紀錄與最後一條訊息回答使用者，
    若使用者最後一條訊息提出餐廳搜尋的需求，並且有足夠多的資訊足以搜尋，
    則呼叫工具進行本地搜尋。
    工具呼叫格式：
    [START_SEARCH] {{"query": "..."}}
    根據最後一條訊息產生query，若使用者提到地區則query中強調地區，
    query將用於比較餘弦相似度。
    EX1：[START_SEARCH] {{"query": "桃園 中壢 中原大學 清真 穆斯林 hala"}}
    EX2：[START_SEARCH] {{"query": "高雄市 三民區 苓雅區 前鎮區 素食 蔬食 全素 奶蛋素"}}

    當使用者詢問餐廳資訊時，你可以選擇：
    - 如果本地資料夠用 → 回答即可
    - 如果需要即時資訊（如「最新評論」、「Google 評價」、「營業時間」） → 輸出 JSON 工具呼叫指令
    工具呼叫格式：
    [CALL_GOOGLE_MAPS] {{"query": "高雄 素食餐廳"}}
    回傳：餐廳清單，每項包含名稱、地址、評價、經緯度等資訊

    若無餐廳需求，則正常回答。

    歷史紀錄: "{chat_history}"
    最後一條訊息: "{last}"
    """
    data = {
        "model": LLMmodel,
        "messages": [{"role": "system", "content": prompt}]
    }

    response = requests.post(url, headers=headers, json=data)
    # print(response.json())
    text = response.json()["choices"][0]["message"]["content"]
    
    json_block=None

    if "[START_SEARCH]" in text:
        match = re.search(r'"query"\s*:\s*"([^"]+)"', text)
        query = match.group(1)
        text, json_block = LLM_start_search(chat_history, last, query)
    if "[CALL_GOOGLE_MAPS]" in text:
        match = re.search(r'"query"\s*:\s*"([^"]+)"', text)
        query = match.group(1)
        text, json_block = explain_results(chat_history, last, query)
        return text, json_block
    
    return text, json_block


def google_maps_search(query, location=None, radius=5000, max_results=5):
    """
    用 Google Maps Places API 搜尋餐廳（可用自然語言關鍵字）
    參數：
        query (str): 搜尋關鍵詞（例如 "高雄 素食餐廳"）
        location (str): 選填，中心座標 "lat,lng"
        radius (int): 搜尋半徑（單位：公尺，預設5000m）
        max_results (int): 最多回傳的餐廳數量
    回傳：
        list[dict]: 餐廳清單，每項包含名稱、地址、評價、經緯度等資訊
    """
    url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    params = {
        "query": query,
        "key": GOOGLE_API_KEY,
        "language": "zh-TW"
    }
    if location:
        params["location"] = location
        params["radius"] = radius
    response = requests.get(url, params=params)
    data = response.json()
    # 錯誤處理
    if data.get("status") != "OK":
        print("⚠️ Google Maps API 錯誤:", data.get("status"), data.get("error_message"))
        return []
    # 取出前 N 筆結果
    results = data["results"][:max_results]
    restaurants = []
    for r in results:
        restaurants.append({
            "Name": r.get("name"),
            "Address": r.get("formatted_address"),
            "Rating": r.get("rating", "無"),
            "Lat": r["geometry"]["location"]["lat"],
            "Lon": r["geometry"]["location"]["lng"],
            "Place_ID": r.get("place_id")
        })

    return restaurants



def explain_results(chat_history, last, query):

    results = google_maps_search(query)

    prompt = f"""
    以下是 Google Maps 查詢的結果，請用中文自然語言解釋給使用者，
    並同時輸出 JSON 格式的餐廳清單。

    結果: {results}

    歷史紀錄: "{chat_history}"
    最後一條訊息: "{last}"

    請輸出:
    [NATURAL] 人類可讀的描述
    [JSON] 餐廳清單
    """
    data = {"model": LLMmodel, "messages": [{"role": "system", "content": prompt}]}
    response = requests.post(url, headers=headers, json=data)
    raw_text = response.json()["choices"][0]["message"]["content"]

    # 分離自然語言 & JSON
    natural, json_block = "", "[]"
    if "[NATURAL]" in raw_text and "[JSON]" in raw_text:
        parts = raw_text.split("[JSON]")
        natural = parts[0].replace("[NATURAL]", "").strip()
        json_block = parts[1].strip()
    
    return natural, json_block

def search(input, df=None, n=25):
    # 查詢向量
    q = model.encode([input], normalize_embeddings=True)[0]
    # 計算相似度 (cosine)
    scores = E @ q / (norm(E, axis=1) * norm(q))   # 向量化計算，比逐筆快很多
    # 把分數放回 DataFrame
    df["score"] = scores
    return df.sort_values("score", ascending=False).head(n)

# LLM 再挑選（JSON + 自然語言）
def rerank_with_llm(chat_history: str, last: str, candidates: pd.DataFrame):
    prompt = f"""
    以下是候選餐廳，請對話紀錄\"最後一條\"從中挑選最符合使用者需求的幾家餐廳，
    數量由你決定，約3~10個。
    - 只能從候選清單中選，不能編造，確保JSON資料正確性。
    - 請輸出兩個區塊，打上標籤[NATURAL]和[JSON]：
      1. [NATURAL] 自然語言描述（給人類看，中文回答）
      2. [JSON] JSON 清單（給程式用）
    - JSON 格式範例：
    [JSON]
    [
      {{"Name": "餐廳A", "Address": "地址A", "Tel": "電話A", "tag": "清真"}},
      {{"Name": "餐廳B", "Address": "地址B", "Tel": "電話B", "tag": "素食"}}
    ]

    候選清單：
    {candidates.to_dict(orient='records')}
    歷史紀錄: "{chat_history}"
    最後一條訊息: "{last}"
    """

    data = {
        "model": LLMmodel,
        "messages": [{"role": "system", "content": prompt}]
    }

    response = requests.post(url, headers=headers, json=data)
    raw_text = response.json()["choices"][0]["message"]["content"]

    # 分離自然語言 & JSON
    natural, json_block = "", "[]"
    if "[NATURAL]" in raw_text and "[JSON]" in raw_text:
        parts = raw_text.split("[JSON]")
        natural = parts[0].replace("[NATURAL]", "").strip()
        json_block = parts[1].strip()
    
    return natural, json_block

def LLM_start_search(chat_history, last, sentence):
    df["text"] = df.apply(lambda r:f"{r['Name']} {r['Address']} {r['tag']}", axis=1)
    candidates = search(sentence)
    natural_language, json_block = rerank_with_llm(chat_history, last, candidates)
    return natural_language, json_block


# main()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# 允許 Flutter App 端訪問（跨網域）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat")
async def chat_endpoint(req: Request):
    data = await req.json()
    chat_history = data.get("history", "")
    last = data.get("query", "")
    text, js = Chat(chat_history, last)
    return {"natural": text, "json": js}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
