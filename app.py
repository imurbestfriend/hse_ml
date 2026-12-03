#Пользовался помощью ИИшки
import csv
import pickle
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


ROOT = Path(__file__).resolve().parent
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats"
]
BLUE = "#3977ad"


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return (
        pd.read_csv(ROOT / "data/cars_train.csv"),
        pd.read_csv(ROOT / "data/cars_test.csv")
    )


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(",", "")
    numbers = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)]
    if not numbers:
        return np.nan, np.nan
    torque = numbers[0]
    rpm = max(numbers[1:]) if len(numbers) > 1 else np.nan
    if "kgm" in text or "kgf" in text:
        torque *= 9.80665
    return torque, rpm


def prepare_features(data, artifact):
    missing = [column for column in RAW_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(missing))
    if data.empty:
        raise ValueError("В таблице нет строк с автомобилями.")
    features = data[RAW_COLUMNS].copy()
    for column in ["mileage", "engine", "max_power"]:
        features[column] = (
            features[column].astype("string")
            .str.extract(r"(\d+(?:\.\d+)?)", expand=False).astype(float)
        )
    for column in ["year", "km_driven", "seats"]:
        features[column] = pd.to_numeric(features[column], errors="raise")
    features[["torque", "max_torque_rpm"]] = pd.DataFrame(
        features["torque"].map(parse_torque).tolist(), index=features.index
    )
    medians = artifact["medians"]
    features[medians.index] = features[medians.index].fillna(medians)
    categories = ["name", "fuel", "seller_type", "transmission", "owner"]
    if features[categories].isna().any().any():
        raise ValueError("Заполните название автомобиля и категориальные признаки.")
    if not np.isfinite(features[["year", "km_driven"]].to_numpy(dtype=float)).all():
        raise ValueError("Год выпуска и пробег должны быть заполнены числами.")
    if (features["year"] <= 0).any() or (features["km_driven"] < 0).any():
        raise ValueError("Год должен быть положительным, а пробег — неотрицательным.")
    features[["engine", "seats"]] = features[["engine", "seats"]].astype(int)
    features["name"] = (
        features["name"].astype("string")
        .str.replace("Land Rover", "Land-Rover", regex=False)
        .str.split().str[:2].str.join(" ")
    )
    features["age"] = artifact["reference_year"] - features["year"]
    features["age_squared"] = features["age"] ** 2
    return features.drop(columns="year")


def predict_prices(data, artifact):
    features = prepare_features(data, artifact)
    return artifact["model"].predict(features)


def show_eda(train, test, artifact):
    selection = st.selectbox("Выборка", ["Train", "Test"])
    raw = train if selection == "Train" else test
    left, middle, right = st.columns(3)
    left.metric("Автомобилей", f"{len(raw):,}".replace(",", " "))
    middle.metric("Столбцов", raw.shape[1])
    right.metric("Медианная цена", f"{raw['selling_price'].median():,.0f}".replace(",", " "))
    st.caption("Здесь показана исходная выборка до удаления дубликатов. Цены — в единицах исходного датасета.")

    data = prepare_features(raw, artifact)
    data["year"] = raw["year"]
    data["selling_price"] = raw["selling_price"]
    numeric = [
        "year", "selling_price", "km_driven", "mileage", "engine",
        "max_power", "torque", "seats", "max_torque_rpm"
    ]
    left, right = st.columns(2)
    with left:
        st.subheader("Распределение признака")
        column = st.selectbox("Признак", numeric, index=1)
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.hist(data[column], bins=40, color=BLUE, edgecolor="white")
        ax.set(xlabel=column, ylabel="Количество автомобилей")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Связь с ценой")
        column = st.selectbox("Признак по оси X", [c for c in numeric if c != "selling_price"], index=4)
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.scatter(data[column], data["selling_price"], s=12, alpha=0.35, color=BLUE)
        ax.set(xlabel=column, ylabel="selling_price")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Корреляции числовых признаков")
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    sns.heatmap(
        data[numeric].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Для графиков единицы измерения удалены, числовые пропуски заполнены медианами train.")
    with st.expander("Посмотреть исходные данные"):
        st.dataframe(raw, hide_index=True)


def show_car_form(train, artifact):
    with st.form("car"):
        left, middle, right = st.columns(3)
        with left:
            name = st.text_input("Марка и модель", "Maruti Swift Dzire VDI")
            year = st.number_input("Год выпуска", 1900, int(artifact["reference_year"]), 2015)
            km = st.number_input("Пробег, км", min_value=0, value=50000, step=1000)
            fuel_options = sorted(train["fuel"].unique())
            fuel = st.selectbox("Топливо", fuel_options, index=fuel_options.index("Diesel"))
        with middle:
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
            power = st.number_input("Мощность, bhp", min_value=0.1, value=81.86)
            mileage = st.number_input("Экономичность, км/л или км/кг", min_value=0.0, value=19.37)
            transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
        with right:
            torque = st.number_input("Крутящий момент, Н·м", min_value=0.0, value=160.0)
            rpm = st.number_input("Обороты максимального момента, об/мин", min_value=1, value=3000, step=100)
            seats = st.number_input("Количество мест", min_value=1, max_value=20, value=5)
            seller = st.selectbox("Тип продавца", sorted(train["seller_type"].unique()))
            owner = st.selectbox("Владелец", sorted(train["owner"].unique()))
        submitted = st.form_submit_button("Оценить стоимость", type="primary")

    if submitted:
        if not name.strip():
            st.error("Введите марку и модель автомобиля.")
            return
        car = pd.DataFrame([{
            "name": name, "year": year, "km_driven": km, "fuel": fuel,
            "seller_type": seller, "transmission": transmission, "owner": owner,
            "mileage": mileage, "engine": engine, "max_power": power,
            "torque": f"{torque}Nm@ {rpm}rpm", "seats": seats
        }])
        prediction = predict_prices(car, artifact)[0]
        st.metric("Предсказанная цена", f"{prediction:,.0f}".replace(",", " "))
        if prediction < 0:
            st.warning("Модель получила отрицательную цену. Такая оценка ненадёжна.")


def show_csv_prediction(test, artifact):
    st.write("Загрузите CSV с исходными признаками автомобилей. Столбец selling_price не обязателен.")
    st.caption("Нужные столбцы: " + ", ".join(RAW_COLUMNS))
    st.download_button(
        "Скачать пример CSV", test[RAW_COLUMNS].head(5).to_csv(index=False).encode("utf-8-sig"),
        file_name="cars_example.csv", mime="text/csv"
    )
    uploaded = st.file_uploader("Файл с автомобилями", type="csv")
    if uploaded is not None:
        if uploaded.size == 0:
            st.error("Загружен пустой CSV-файл.")
            return
        try:
            data = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
            result = data.copy()
            result["predicted_price"] = predict_prices(data, artifact)
        except (csv.Error, ValueError, TypeError) as error:
            st.error(f"Не удалось обработать CSV: {error}")
            return
        st.success(f"Получено прогнозов: {len(result)}")
        if (result["predicted_price"] < 0).any():
            st.warning("Для части автомобилей получена отрицательная цена. Такие оценки ненадёжны.")
        st.dataframe(result, hide_index=True)
        st.download_button(
            "Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
            file_name="predictions.csv", mime="text/csv"
        )


def show_coefficients(artifact):
    model = artifact["model"]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = pd.Series(model.named_steps["ridge"].coef_, index=names)
    weights.index = weights.index.str.replace(r"^(cat|num)__", "", regex=True)
    count = st.slider("Сколько коэффициентов показать", 5, min(50, len(weights)), 20)
    selected = weights.loc[weights.abs().nlargest(count).index].sort_values()
    fig, ax = plt.subplots(figsize=(10, max(5, count * 0.3)), layout="constrained")
    ax.barh(selected.index, selected.values, color=[BLUE if value >= 0 else "#cf7853" for value in selected])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Значение коэффициента")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Числовые признаки стандартизированы. Коэффициенты категорий заданы относительно исключённой базовой категории.")
    st.write(f"Свободный член: {model.named_steps['ridge'].intercept_:,.2f}")
    with st.expander("Все коэффициенты"):
        st.dataframe(weights.rename_axis("Признак").reset_index(name="Коэффициент"), hide_index=True)


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")
    artifact = load_model()
    train, test = load_data()
    st.title("Оценка стоимости автомобиля")
    st.caption("Исследование данных и прогноз по характеристикам автомобиля")
    eda_tab, prediction_tab, weights_tab = st.tabs(["Исследование данных", "Прогноз цены", "Коэффициенты"])
    with eda_tab:
        show_eda(train, test, artifact)
    with prediction_tab:
        st.caption(f"Модель обучена на автомобилях до {artifact['reference_year']} года. Цены — в единицах исходного датасета.")
        method = st.radio("Как задать автомобиль", ["Ввести характеристики", "Загрузить CSV"], horizontal=True)
        if method == "Ввести характеристики":
            show_car_form(train, artifact)
        else:
            show_csv_prediction(test, artifact)
    with weights_tab:
        show_coefficients(artifact)


if __name__ == "__main__":
    main()
