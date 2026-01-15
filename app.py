from flask import Flask, render_template, request
import pickle
app=Flask(__name__)

model = pickle.load(open("detect_model.pkl","rb"))
vectorizer = pickle.load(open("tfidf.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    email_text = request.form["email"]
    email_data = vectorizer.transform([email_text])
    result = model.predict(email_data)[0]
    if result==0:
        output = "✅ NORMAL EMAIL"
    else:
        output = "🚨 SPAM EMAIL 🚨"
        
    return render_template("index.html",email=email_text,prediction=output)

if __name__== "__main__":
    app.run(debug=True)
