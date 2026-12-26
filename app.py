import streamlit as st
import yfinance as yf
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pickle

df = pd.read_csv('/content/diabetes_dataset.csv')

st.title("Оценка факторов риска диабета")
st.header("Интерактивный анализ медицинских показателей и прогнозирование на основе моделей машинного обучения")

sns.set_theme(style="whitegrid", palette="Set2")

tab1, tab2, tab3 = st.tabs([
    "Главная",
    "Анализ данных",
    "Предсказание"
])

with tab1:
    with open('/content/text1.txt', 'r', encoding='utf-8') as f:
        text_content = f.read()

    st.markdown(text_content)

with tab2:
    st.write("Исходные данные")
    st.table(df.head())

    with st.expander("Описание данных"):
        with open('/content/text2.txt', 'r', encoding='utf-8') as f:
          additional_content = f.read()

        st.markdown(additional_content)

    options = st.selectbox(
        'Выберите группу графиков для отображения',
        [
            "Анализ целевой переменной",
            "Главные клинические маркеры",
            "Физические показатели и антропометрия",
            "Социально-демографический портрет"
        ],
        index=None,
        placeholder="Выберите категорию графиков"
    )

    if options == "Анализ целевой переменной":
        st.subheader("Анализ целевой переменной")

        fig, ax = plt.subplots(nrows=2, figsize=(7,9))

        sns.countplot(data = df, x = df['diagnosed_diabetes'],ax=ax[0], hue='diagnosed_diabetes', legend=False)
        sns.countplot(data = df, x = df['diabetes_stage'],ax=ax[1], hue='diabetes_stage', legend=False)
        plt.xticks(rotation=90)
        ax[0].set(xlabel='Наличие диагноза', ylabel='Количество', title='Распределение диабета')
        ax[1].set(xlabel='Стадия диабета', ylabel='Количество', title='Распределение стадий диабета')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


    elif options == "Главные клинические маркеры":
        st.subheader("Главные клинические маркеры")

        fig, ax = plt.subplots(nrows=4, figsize=(7, 9))

        sns.violinplot(data = df, x = df['diabetes_stage'], y='hba1c', ax=ax[0], hue='diabetes_stage', legend=False)
        sns.violinplot(data = df, x = df['diabetes_stage'], y ='glucose_fasting', ax=ax[1], hue='diabetes_stage', legend=False)
        sns.violinplot(data = df, x = df['diabetes_stage'],y = 'glucose_postprandial', ax=ax[2], hue='diabetes_stage', legend=False)
        sns.violinplot(data = df, x = df['diabetes_stage'], y='insulin_level', ax=ax[3], hue='diabetes_stage', legend=False)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    elif options == "Физические показатели и антропометрия":
        st.subheader("Физические показатели и антропометрия")

        fig, ax = plt.subplots(1, 2, figsize=(7, 8))

        sns.boxplot(data=df, x="diabetes_stage", y="bmi", hue="diabetes_stage", legend=False, ax=ax[0])
        ax[0].set(title="Индекс массы тела (ИМТ) \nпо стадиям диабета", xlabel="Стадия диабета", ylabel="ИМТ (кг/м²)")
        ax[0].tick_params(axis="x", rotation=20)

        sns.boxplot(data=df, x="diabetes_stage", y="waist_to_hip_ratio", hue="diabetes_stage", legend=False, ax=ax[1])
        ax[1].set(title="Соотношение талии к бёдрам \nпо стадиям диабета", xlabel="Стадия диабета", ylabel="Индекс талия / бёдра")
        ax[1].tick_params(axis="x", rotation=20)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    elif options == "Социально-демографический портрет":
        st.subheader("Социально-демографический портрет")

        fig, ax = plt.subplots(nrows=3, figsize=(8, 9))

        ct = pd.crosstab(df['diabetes_stage'], df['gender'], normalize='index') * 100
        ct.plot(kind='bar', stacked=True, ax=ax[0])
        ax[0].set_title("Распределение по полу")
        ax[0].set_xlabel("Стадия диабета")
        ax[0].set_ylabel("Доля пациентов (%)")
        ax[0].legend(title="Пол", loc='upper left', bbox_to_anchor=(1.02, 1))

        ct = pd.crosstab(df['diabetes_stage'], df['ethnicity'], normalize='index') * 100
        ct.plot(kind='bar', stacked=True, figsize=(7,8), ax=ax[1])
        ax[1].set_title("Распределение по этническим группам")
        ax[1].set_xlabel("Стадия диабета")
        ax[1].set_ylabel("Количество")
        ax[1].tick_params(axis="x", rotation=45)
        ax[1].legend(title="Этническая группа", loc='upper left', bbox_to_anchor=(1.02, 1))

        sns.histplot(data=df, x ='age', hue='diabetes_stage', kde=True, element="step", common_norm=False, ax=ax[2])
        ax[2].set(xlabel="Возраст (лет)", ylabel="Плотность / Количество", title='Распределение возраста по стадиям диабета')
        sns.move_legend(ax[2], loc='upper left', bbox_to_anchor=(1.02, 1), title="Стадия диабета")


        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.write("Здесь можно на основе введенных данных предсказать, есть ли диабет, и рассчитать балл риска его развития.")

    age = st.slider('Возраст', 0, 99, 45)
    family = st.radio('Есть ли диабет у кого-то из членов Вашей семьи?', ['Да', 'Нет'])
    family_history_diabetes = 1 if family == 'Да' else 0

    physical_activity_minutes_per_week = st.slider(
        'Сколько примерно минут Вы занимаетесь физической активностью в неделю?',
        int(df['physical_activity_minutes_per_week'].min()),
        int(df['physical_activity_minutes_per_week'].max()),
        value=150, step=30
    )
    screen_time_hours_per_day = st.slider(
        'Сколько часов в день вы пользуетесь телефоном?',
        float(df['screen_time_hours_per_day'].min()),
        float(df['screen_time_hours_per_day'].max()),
        value=4.0, step=0.5
    )
    diet_score = st.slider(
        'Оценка качества питания (от 0 до 10)',
        float(df['diet_score'].min()),
        float(df['diet_score'].max()),
        value=float(df['diet_score'].median()), step=0.5
    )

    height = st.number_input('Введите свой рост (в см)', min_value=50.0, max_value=250.0, value=170.0)
    body_mass = st.number_input('Введите свой вес (в кг)', min_value=20.0, max_value=300.0, value=70.0)
    if height > 0:
        bmi = body_mass / ((height / 100) ** 2)
    else:
        bmi = float(df['bmi'].median())

    waist = st.number_input('Введите окружность талии (в см)', min_value=30.0, max_value=250.0, value=80.0)
    hip = st.number_input('Введите окружность бедер (в см)', min_value=40.0, max_value=250.0, value=95.0)
    if hip > 0:
        waist_to_hip_ratio = waist / hip
    else:
        waist_to_hip_ratio = float(df['waist_to_hip_ratio'].median())

    hdl_cholesterol = st.number_input(
        'Введите уровень холестерина липопротеинов высокой плотности (ЛПВП) — необязательно',
        value=None
    )
    ldl_cholesterol = st.number_input(
        'Введите уровень холестерина липопротеинов низкой плотности (ЛПНП) — необязательно',
        value=None
    )
    glucose_fasting = st.number_input(
        'Введите уровень глюкозы в плазме крови натощак — необязательно',
        value=None
    )
    hba1c = st.number_input(
        'Введите уровень гликированного гемоглобина — необязательно',
        value=None
    )
    triglycerides = st.number_input(
        'Введите уровень триглицеридов — необязательно',
        value=None
    )


    def get_val(val, col_name):
        return float(df[col_name].median()) if val is None else val


    with open('linear_regression_model.pkl', 'rb') as f:
        loaded_regression_bundle = pickle.load(f)
    with open('xgb_classification_model.pkl', 'rb') as f:
        knn_pipeline = pickle.load(f)

    required_cols = list(knn_pipeline.feature_names_in_)
    base_values = {
        col: (float(df[col].median()) if pd.api.types.is_numeric_dtype(df[col]) else df[col].mode()[0])
        for col in required_cols
    }
    input_row = pd.DataFrame([base_values])

    user_updates = {
        'age': age,
        'physical_activity_minutes_per_week': physical_activity_minutes_per_week,
        'family_history_diabetes': family_history_diabetes,
        'bmi': bmi,
        'waist_to_hip_ratio': waist_to_hip_ratio,
        'hdl_cholesterol': get_val(hdl_cholesterol, 'hdl_cholesterol'),
        'ldl_cholesterol': get_val(ldl_cholesterol, 'ldl_cholesterol'),
        'glucose_fasting': get_val(glucose_fasting, 'glucose_fasting'),
        'hba1c': get_val(hba1c, 'hba1c')
    }

    for col, val in user_updates.items():
        if col in input_row.columns:
            input_row[col] = val

    reg_df = pd.DataFrame([{
        'family_history_diabetes': family_history_diabetes,
        'age': age,
        'physical_activity_minutes_per_week': physical_activity_minutes_per_week,
        'bmi': bmi,
        'hdl_cholesterol': get_val(hdl_cholesterol, 'hdl_cholesterol'),
        'diet_score': diet_score,
        'screen_time_hours_per_day': screen_time_hours_per_day,
        'triglycerides': get_val(triglycerides, 'triglycerides')
    }])


    btn1 = st.button('Оценить вероятность диабета', use_container_width=True)
    btn2 = st.button('Рассчитать индекс риска', use_container_width=True)

    if btn1:
        yes_no = knn_pipeline.predict(input_row)[0]
        proba = knn_pipeline.predict_proba(input_row)[0][1]
        if yes_no == 1:
            st.error(f"Диабет: **Да**")
        else:
            st.success(f"Диабет: **Нет**")

    if btn2:
        reg_cols = loaded_regression_bundle['scaler'].feature_names_in_
        reg_input_scaled = loaded_regression_bundle['scaler'].transform(reg_df[reg_cols])
        risk_score = loaded_regression_bundle['model'].predict(reg_input_scaled)[0]
        st.info(f"Оценка балла риска: **{risk_score:.2f}**")


