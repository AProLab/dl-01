import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time


class LinearRegressionModel:
    """경사 하강법으로 단순 선형 회귀 학습"""
    def __init__(self, x, y, lr=0.01):
        self.x = np.array(x)
        self.y = np.array(y)
        self.lr = lr
        self.a = 0.0
        self.b = 0.0
        self.n = len(self.x)

    def step(self):
        """한 epoch 학습 (가중치 업데이트 후 예측값 반환)"""
        y_pred = self.predict(self.x)
        error = self.y - y_pred

        a_diff = (2 / self.n) * sum(-self.x * error)
        b_diff = (2 / self.n) * sum(-error)

        self.a -= self.lr * a_diff
        self.b -= self.lr * b_diff

        return self.predict(self.x)

    def predict(self, x):
        return self.a * np.array(x) + self.b


class RegressionPlot:
    """산점도와 회귀직선 시각화"""
    def __init__(self, data):
        self.data = data
        self.fig = go.Figure()
        self._init_chart()

    def _init_chart(self):
        # 산점도 추가
        self.fig.add_trace(go.Scatter(
            x=self.data["x"],
            y=self.data["y"],
            mode="markers",
            name="data"
        ))
        # 회귀 직선 (초기 빈 값)
        self.fig.add_trace(go.Scatter(
            x=self.data["x"],
            y=[0]*len(self.data),
            mode="lines",
            line=dict(color="red", width=3),
            name="regression"
        ))
        self.fig.update_yaxes(range=[0, 110])

    def update_line(self, y_values):
        """회귀선 업데이트"""
        self.fig.data[1].y = y_values

    def render(self, placeholder):
        """Streamlit placeholder에 차트 반영"""
        placeholder.plotly_chart(
            self.fig,
            use_container_width=True,
            config={'displayModeBar': False}
        )


class LinearRegressionApp:
    """Streamlit 앱 실행"""
    def __init__(self):
        x = [2, 4, 6, 8, 10]
        y = [65, 70, 84, 92, 98]
        self.data = pd.DataFrame({"x": x, "y": y})
        self.model = LinearRegressionModel(x, y)
        self.plot = RegressionPlot(self.data)

    def execute_linear_regression(self, epochs=1000, delay=1):
        chart_placeholder = st.empty()
        text_placeholder = st.empty()

        for epoch in range(epochs + 1):
            y_pred = self.model.step()
            self.plot.update_line(y_pred)

            if epoch % 10 == 0:
                self.plot.render(chart_placeholder)
                text_placeholder.text(f"epoch: {epoch}, a: {self.model.a:.3f}, b: {self.model.b:.3f}")
                time.sleep(delay)
    
    def run(self):
        if st.button("선형회귀 실행"):
            self.execute_linear_regression()
                  

if __name__ == "__main__":
    app = LinearRegressionApp()
    app.run()