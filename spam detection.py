import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.feature_extraction.text import CountVectorizer

# 1. Dataset load karo
dataset = pd.read_csv(r"C:\Users\TECHNOSELLERS\Downloads\archive (4)\spam.csv", encoding="latin-1")

# 2. Sirf Category aur Message rakho
dataset = dataset[["Category", "Message"]]

# 3. Features aur Labels
X = dataset["Message"]
y = dataset["Category"]

# 4. Vectorization
cv = CountVectorizer()
X = cv.fit_transform(X)

# 5. Split data
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Model train karo
model = SVC()
model.fit(x_train, y_train)

print("✅ Training complete!")
print("📊 Accuracy on test data:", model.score(x_test, y_test))

# 7. Loop for real-time email spam detection
while True:
    email = input("\nPaste an EMAIL text (or 'quit' to stop): ").strip()
    
    if email.lower() == "quit":
        print("👋 Exiting program...")
        break
    
    if not email:
        print("⚠️ Please enter some email text.")
        continue
    
    try:
        # Email ko vector me badlo
        email_vec = cv.transform([email])
        
        # Predict karo
        pred = model.predict(email_vec)[0]
        
        if pred.lower() == "spam":
            print("🚨 This EMAIL is SPAM!\n")
        else:
            print("✅ This EMAIL is NOT Spam.\n")
    
    except Exception as e:
        print("❌ Error during prediction:", e)
