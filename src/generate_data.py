import os
import time
import requests
import pandas as pd
import re
from tqdm import tqdm

# Конфигурация
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"
OUTPUT_FILE = "data/raw/exit_interviews_finale.csv"  # для теста
TEXTS_PER_CLASS = 200  

# Словарь классов и промптов
CLASSES = {
    "зарплата": "Ты — сотрудник, который увольняется из-за низкой заработной платы или несправедливой оплаты труда.",
    "коллектив": "Ты — сотрудник, который увольняется из-за конфликтов в коллективе, плохой атмосферы или токсичных коллег.",
    "руководство": "Ты — сотрудник, который увольняется из-за стиля управления руководителя, отсутствия поддержки или микроменеджмента.",
    "развитие": "Ты — сотрудник, который увольняется из-за отсутствия карьерного роста, обучения или профессионального развития.",
    "условия_труда": "Ты — сотрудник, который увольняется из-за тяжелых условий труда, переработок, неудобного графика или отсутствия удаленки."
}

PROMPT_TEMPLATE = """
Ты — сотрудник, который увольняется. {role}
Напиши ТОЛЬКО текст своего монолога (3-5 предложений) на русском языке.
Не пиши "Вот пример", "Конечно", не используй диалоги и вопросы.
Не упоминай слово "{class_name}" напрямую.
Опиши конкретную ситуацию или чувства.

Твой монолог:
"""

def is_valid(text):
    if not text or len(text) < 30:
        return False
    # Китайские символы
    if re.search(r'[\u4e00-\u9fff]', text):
        return False
    # Английские буквы (кроме отдельных акронимов, но для простоты — запрещаем)
    if re.search(r'[a-zA-Z]', text):
        return False
    # Мусорные фразы
    bad_phrases = ["вот пример", "конечно, вот", "请忽略", "翻译", "当然", "示例"]
    if any(p in text.lower() for p in bad_phrases):
        return False
    # Начинается с "Вот"
    if text.strip().lower().startswith("вот"):
        return False
    return True

def generate_text(class_name, role):
    prompt = PROMPT_TEMPLATE.format(role=role, class_name=class_name)
    
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "num_predict": 150
        }
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=180)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "").strip()
    except Exception as e:
        print(f"Ошибка при генерации для {class_name}: {type(e).__name__}: {e}")
        return None

def main():
    # Создаем директорию, если её нет
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    data = []
    
    print(f"Начинаем генерацию {TEXTS_PER_CLASS * len(CLASSES)} текстов...")
    
    for class_name, role in CLASSES.items():
        print(f"\nГенерация класса: {class_name}")
        
        for i in tqdm(range(TEXTS_PER_CLASS), desc=class_name):
            text = generate_text(class_name, role)
            
            if is_valid(text):
                data.append({"text": text, "label": class_name})
            else:
                # Если не прошло с первого раза, пробуем еще раз
                time.sleep(1)
                text = generate_text(class_name, role)
                if is_valid(text):
                    data.append({"text": text, "label": class_name})
            
            # Небольшая пауза, чтобы не перегружать Ollama
            time.sleep(0.1)
            
    # Сохраняем в CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\nГотово! Сохранено {len(df)} текстов в {OUTPUT_FILE}")
    if not df.empty and 'label' in df.columns:
        print(df['label'].value_counts())
    else:
        print("Внимание: данные пусты или колонка 'label' отсутствует.")

if __name__ == "__main__":
    main()