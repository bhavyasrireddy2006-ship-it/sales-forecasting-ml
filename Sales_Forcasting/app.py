from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('financial_model (1).pkl', 'rb'))
print("Expected features:", model.n_features_in_)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    units_sold = float(request.form['units_sold'])
    manufacturing_price = float(request.form['manufacturing_price'])
    sale_price = float(request.form['sale_price'])
    gross_sales = float(request.form['gross_sales'])
    discounts = float(request.form['discounts'])
    sales = float(request.form['sales'])
    cogs = float(request.form['cogs'])
    month_number = int(request.form['month_number'])
    year = int(request.form['year'])

    features = np.array([[
        units_sold,
        manufacturing_price,
        sale_price,
        gross_sales,
        discounts,
        sales,
        cogs,
        month_number,
        year
    ]])

    prediction = model.predict(features)

    return render_template(
        'result.html',
        prediction_text=f'Predicted Profit: {prediction[0]:,.2f}'
    )

if __name__ == "__main__":
    app.run(debug=True)