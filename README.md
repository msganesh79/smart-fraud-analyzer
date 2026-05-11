# Smart Financial Fraud Analyzer

An industry-level, AI-powered web application for detecting financial fraud using statistical and machine learning techniques. Built with Python and Streamlit, this platform features an interactive dashboard, real-time transaction simulation, and comprehensive reporting.

## Abstract
Financial fraud is a growing concern, and traditional rule-based systems often fail to catch sophisticated anomalies. This project introduces a hybrid approach combining statistical techniques (Z-Score Normalization and Median Aggregation) with Machine Learning (Isolation Forest, Local Outlier Factor, and Logistic Regression) to build robust user spending profiles and accurately flag suspicious transactions. The platform provides a modern, dark-themed UI to visualize risk in real-time.

## Problem Statement
Detecting fraud in massive volumes of transaction data requires analyzing user behavior and identifying anomalies efficiently. Existing solutions lack intuitive visualizations and the ability to detect both context-less extreme outliers and subtle behavioral deviations.

## Objectives
1. Implement Z-Score Normalization to detect extreme spending outliers.
2. Use Median Aggregation to construct stable user behavioral profiles.
3. Combine statistical methods with Machine Learning for high-accuracy fraud detection.
4. Develop an interactive, professional dashboard for financial analysts.

## Algorithms Used
- **Z-Score Normalization:** Measures how many standard deviations a transaction amount is from the user's historical average. `z = (x - mean) / std_dev`
- **Median Aggregation:** Calculates the median spending behavior. Since median is robust to outliers, comparing transactions to the median helps identify subtle anomalies.
- **Isolation Forest:** An unsupervised anomaly detection algorithm that isolates anomalies rather than profiling normal data points.
- **Local Outlier Factor (LOF):** Computes the local density deviation of a given data point with respect to its neighbors.
- **Logistic Regression:** A supervised learning algorithm to predict the probability of fraud if labeled data is available.

## Deployment Guide (Streamlit)

1. Ensure Python 3.9+ is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the data generator to create synthetic data:
   ```bash
   python utils/data_generator.py
   ```
4. Start the Streamlit server:
   ```bash
   streamlit run app.py
   ```
5. Navigate to `http://localhost:8501` in your browser.

## Future Scope
- Integration with real-time streaming pipelines (e.g., Kafka).
- Implementing deep learning models (Autoencoders) for complex pattern recognition.
- Connecting to cloud databases for scalable data storage.

## Conclusion
The Smart Financial Fraud Analyzer successfully demonstrates a scalable, accurate, and visually compelling solution for transaction monitoring and anomaly detection, bridging the gap between raw ML predictions and actionable human insights.
