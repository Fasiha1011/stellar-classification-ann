
import os
import joblib
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request

app = Flask(__name__)

# Load ANN model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "stellar_ann_model.keras")
)

# Load preprocessing objects
imputer = joblib.load(os.path.join(BASE_DIR, "imputer.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

# Original feature order
features = [
    "alpha", "delta", "u", "g",
    "r", "i", "z", "redshift"
]

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        try:
            values = []

            for feature in features:

                value = request.form.get(feature, "").strip()

                if not value:
                    raise ValueError(
                        f"Please enter {feature}."
                    )

                number = float(value)

                if not np.isfinite(number):
                    raise ValueError(
                        f"Invalid value for {feature}."
                    )

                values.append(number)

            input_data = np.array(values).reshape(1, -1)

            # Apply training preprocessing
            input_data = imputer.transform(input_data)
            input_data = scaler.transform(input_data)

            # ANN prediction
            prediction = model.predict(
                input_data,
                verbose=0
            )

            predicted_index = np.argmax(prediction[0])

            predicted_class = encoder.inverse_transform(
                [predicted_index]
            )[0]

            confidence = prediction[0][predicted_index] * 100

            return render_template(
                "result.html",
                prediction=predicted_class,
                confidence=round(float(confidence), 2)
            )

        except ValueError as e:

            return render_template(
                "index.html",
                error=str(e)
            )

        except Exception as e:

            return render_template(
                "index.html",
                error=f"Prediction error: {str(e)}"
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
