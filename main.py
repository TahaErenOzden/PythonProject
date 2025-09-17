import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # tokenizers uyarısını kapat

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pyttsx3
import sounddevice as sd
import numpy as np
import speech_recognition as sr

# -------------------------
# 1) MODEL YÜKLEME (CPU veya M4 CPU)
# -------------------------
print("📥 Loading model... (this may take a while first time)")
model_name = "microsoft/DialoGPT-medium"  # Chatbot için uygun model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# -------------------------
# 2) SES MOTORU
# -------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # konuşma hızı
voices = engine.getProperty('voices')
for v in voices:
    if "english" in v.name.lower():
        engine.setProperty('voice', v.id)
        break

def speak(text):
    engine.say(text)
    engine.runAndWait()

# -------------------------
# 3) MİKROFON (sounddevice)
# -------------------------
r = sr.Recognizer()

def listen(duration=5):
    print("🎤 Speak now...")
    recording = sd.rec(int(duration * 16000), samplerate=16000, channels=1, dtype='int16')
    sd.wait()
    audio_data = sr.AudioData(recording.tobytes(), 16000, 2)
    try:
        text = r.recognize_google(audio_data, language="en-US")
        return text
    except:
        return "Sorry, I didn't catch that."

# -------------------------
# 4) SEVİYE SÖZLÜĞÜ
# -------------------------
levels = {
    "A1": "You are an English tutor. Speak very slowly. Use simple words. Teach greetings, introductions, and basic daily expressions.",
    "A2": "You are an English tutor. Speak slowly. Use simple past tense and daily topics like family, hobbies, and shopping.",
    "B1": "You are an English tutor. Speak clearly. Ask about travel, future plans, and work. Use intermediate grammar.",
    "B2": "You are an English tutor. Encourage discussions. Ask opinions. Correct grammar mistakes more strictly.",
    "C1": "You are an advanced English tutor. Talk about academic topics, job interviews, and news articles.",
    "C2": "You are a fluent English tutor. Talk naturally, using idioms and advanced expressions. Test user's fluency."
}

current_level = "A1"
correct_streak = 0

# -------------------------
# 5) CHAT FONKSİYONU
# -------------------------
def chat_with_level(user_input, level):
    prompt = f"{levels[level]} User said: '{user_input}'. Reply in short and clear sentences."
    inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors="pt")
    outputs = model.generate(inputs, max_length=100, pad_token_id=tokenizer.eos_token_id)
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return reply

# -------------------------
# 6) SEVİYE KONTROLÜ
# -------------------------
def update_level(is_correct, current_level):
    global correct_streak
    if is_correct:
        correct_streak += 1
    else:
        correct_streak = 0

    if correct_streak >= 10:
        next_levels = ["A1", "A2", "B1", "B2", "C1", "C2"]
        idx = next_levels.index(current_level)
        if idx < len(next_levels) - 1:
            new_level = next_levels[idx + 1]
            print(f"\n🎉 Congrats! You are now {new_level} level!\n")
            speak(f"Congratulations! You are now {new_level} level!")
            return new_level
    return current_level

# -------------------------
# 7) ANA DÖNGÜ
# -------------------------
print("✅ English Speaking Tutor is ready!")
speak("Hello! Let's start practicing English.")

while True:
    user_input = listen()
    print("You:", user_input)

    reply = chat_with_level(user_input, current_level)
    print("Bot:", reply)
    speak(reply)

    # Basit doğruluk ölçümü
    is_correct = len(user_input.split()) > 2
    current_level = update_level(is_correct, current_level)