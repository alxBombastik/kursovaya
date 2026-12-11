import os
import json
import time
import random
import requests
import pandas as pd
from tqdm import tqdm

# Конфигурация
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"
OUTPUT_FILE = "data/raw/exit_interviews.csv"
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
{role}
Напиши реалистичное exit-интервью (заключительное собеседование при увольнении) на русском языке.
Требования:
- 3-5 предложений.
- Разговорный, естественный стиль.
- Не упоминай слово "{class_name}" напрямую.
- Опиши конкретную ситуацию или чувства.

Текст интервью:
"""

def generate_text(class_name, role):
    prompt = PROMPT_TEMPLATE.format(role=role, class_name=class_name)
    
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.8,  # Немного креативности для разнообразия
            "top_p": 0.9,
            "num_predict": 150   # Ограничиваем длину ответа (3-5 предложений)
        }
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "").strip()
    except Exception as e:
        print(f"Ошибка при генерации для {class_name}: {e}")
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
            
            if text and len(text) > 20:  # Простая проверка на адекватность
                data.append({
                    "text": text,
                    "label": class_name
                })
            else:
                # Если не получилось с первого раза, пробуем еще раз (опционально)
                time.sleep(1)
                text = generate_text(class_name, role)
                if text and len(text) > 20:
                    data.append({"text": text, "label": class_name})
            
            # Небольшая пауза, чтобы не перегружать Ollama
            time.sleep(0.1)
            
    # Сохраняем в CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\nГотово! Сохранено {len(df)} текстов в {OUTPUT_FILE}")
    print(df['label'].value_counts())

if __name__ == "__main__":
    main()