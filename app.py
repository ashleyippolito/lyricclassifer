from flask import Flask, request, render_template_string, jsonify
from classify_lyric_sentiment import classify_lyric_sentiment

app = Flask(__name__)

HTML_PAGE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Song Lyric Sentiment Classifier</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f7f9fa; }
        .container { max-width: 540px; margin: auto; background: #fff; padding: 30px 40px 40px 40px; border-radius: 10px; box-shadow: 0 2px 8px #0001; }
        textarea { width: 100%; padding: 12px; margin: 12px 0; border-radius: 6px; border: 1px solid #ccc; font-size: 1.1em; }
        button { padding: 12px 28px; background: #2a7ae2; color: #fff; border: none; border-radius: 6px; font-size: 1.1em; cursor: pointer; }
        button:hover { background: #1558b0; }
        .result { margin-top: 28px; font-weight: bold; font-size: 1.2em; color: #2a7ae2; }
        h2 { color: #2a7ae2; }
        label { font-weight: 500; }
    </style>
</head>
<body>
    <div class="container">
        <h2>Song Lyric Sentiment Classifier</h2>
        <form id="lyricForm">
            <label for="lyric">Enter a lyric:</label><br>
            <textarea id="lyric" name="lyric" rows="3" placeholder="Type or paste a song lyric here..." required></textarea><br>
            <button type="submit">Predict Sentiment</button>
        </form>
        <div class="result" id="result"></div>
    </div>
    <script>
        document.getElementById('lyricForm').onsubmit = async function(e) {
            e.preventDefault();
            const lyric = document.getElementById('lyric').value;
            document.getElementById('result').textContent = 'Predicting...';
            const res = await fetch('/classify', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ lyric })
            });
            const data = await res.json();
            document.getElementById('result').textContent = 'Predicted Sentiment: ' + data.prediction;
        };
    </script>
</body>
</html>
'''

@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_PAGE)

@app.route("/classify", methods=["POST"])
def classify():
    data = request.get_json()
    lyric = data.get("lyric", "")
    prediction = classify_lyric_sentiment(lyric)
    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(debug=True)
