import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.express as px


st.set_page_config(page_title="学生成绩分析与预测系统", layout="wide")


st.sidebar.title("📊 导航菜单")
page = st.sidebar.radio(
    "选择功能页面",
    ("项目介绍", "专业数据分析", "成绩预测"),
    index=0
)

# ---------------------- 页面1：项目介绍 ----------------------
if page == "项目介绍":
    st.title("🎓 学生成绩分析与预测系统")
    st.markdown('***')
    
    f1, f2 = st.columns(2)
    with f1:
        st.markdown('## 📖 项目概述')
        st.write("""
        本项目是一个基于Streamlit的学生成绩分析平台，通过数据可视化和机器学习技术，
        帮助教育工作者和学生深入了解学业表现，并预测期末考试成绩。
        """)
        
       
        st.markdown('### 主要特点:')
        st.markdown('''
        - 👓 数据可视化：多维度展示学生学业数据  
        - 🎡 专业分析：按专业分类的详细统计分析  
        - 💻 智能预测：基于机器学习模型的成绩预测  
        - ⏳ 学习建议：根据预测结果提供个性化反馈  
        ''')
    with f2:
        images = [
        {
            'url': '1.png',
            'parm':'项目介绍'
        },
        {
            'url': '2.png',
            'parm':'专业数据分析'
        },
        {
            'url':'3.png',
            'parm':'成绩预测'
        }
        
        ]


        if 'ind' not in st.session_state:
            st.session_state['ind']=0
            

        def nextImg():
            st.session_state['ind'] = (st.session_state['ind']+1) % len(images)

        st.image(images[st.session_state['ind']]['url'],
                 caption=images[st.session_state['ind']]['parm'], 
                 use_container_width=True)

        
        def lastImg():
            st.session_state['ind'] = (st.session_state['ind']-1) % len(images)

        c1, c2 = st.columns(2)

        with c1:
            st.button('上一张',on_click=lastImg,use_container_width=True)

        with c2:
            st.button('下一张',on_click=nextImg,use_container_width=True)


    st.markdown('***')
    
    
    st.markdown('## 🎯 项目目标')
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('### 目标一')
        st.write("分析影响因素")
        st.markdown('''
        - 识别关键学习指标  
        - 探索成绩相关因素  
        - 提供数据支持决策  
        ''')
    with c2:
        st.markdown('### 目标二')
        st.write("可视化展示")
        st.markdown('''
        - 专业对比分析  
        - 性别差异研究  
        - 学习模式识别  
        ''')
    with c3:
        st.markdown('### 目标三')
        st.write("成绩预测")
        st.markdown('''
        - 机器学习模型  
        - 个性化预测  
        - 及时干预预警  
        ''')
    
    st.markdown('***')
    
    
    st.markdown('## 🔧 技术架构')
    o1, o2, o3, o4 = st.columns(4)
    with o1:
        st.text_input('前端框架', 'Streamlit', disabled=True)
    with o2:
        st.text_input('数据处理', 'Pandas, Numpy', disabled=True)
    with o3:
        st.text_input('可视化', 'Plotly, Matplotlib', disabled=True)
    with o4:
        st.text_input('机器学习', 'Scikit-learn', disabled=True)

# ---------------------- 页面2：专业数据分析 ----------------------

elif page == "专业数据分析":
    st.title("📊专业数据分析")
    '-----------------------'
    
    # 读取数据
    df = pd.read_csv("student_data_adjusted_rounded.csv")
    numeric_cols = ["每周学习时长（小时）", "上课出勤率", "期中考试分数", "作业完成率", "期末考试分数"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce") 
    df = df.dropna(subset=["专业", "性别"])
    
    
    st.subheader("🍋‍🟩1.各专业学生学习数据可视化分析")

   
    col_left, col_right = st.columns([0.7,0.3])  


    # ---------------------- 左侧：性别比例柱状图 ----------------------
    with col_left:
        st.markdown("##### 各专业性别比例")
        
        gender_prof = df.groupby(["专业", "性别"]).size().unstack(fill_value=0)
        
        st.bar_chart(gender_prof, use_container_width=True, color=["#4285F4", "#EA4335"])  


    # ---------------------- 右侧：性别比例数据表格 ----------------------
    with col_right:
        st.markdown("##### 性别比例数据")
        
        gender_ratio = df.groupby("专业")["性别"].value_counts(normalize=True).unstack(fill_value=0) * 100
        gender_ratio = gender_ratio.round(1)  
        
        st.dataframe(
            gender_ratio,
            column_config={
                "女": st.column_config.NumberColumn(format="%.1f%%"),
                "男": st.column_config.NumberColumn(format="%.1f%%")
            },
            use_container_width=True
        )
    '------------------------------------'


    # ---------------------- 模块2：各专业学习（分组指标对比柱状图） ----------------------
    with st.container():
        st.subheader("🍅2. 各专业核心学习指标对比")
        col_left, col_right = st.columns([0.7,0.3])
      
        with col_left:
            prof_metrics = df.groupby("专业").agg({
                "每周学习时长（小时）": "mean",
                "上课出勤率": "mean",
                "期末考试分数": "mean"
            }).round(2)
           
            prof_metrics = prof_metrics.reset_index()
            
            prof_metrics_melt = pd.melt(
                prof_metrics,
                id_vars="专业",
                value_vars=["每周学习时长（小时）", "上课出勤率", "期末考试分数"],
                var_name="指标类型",
                value_name="指标均值"
             )
           
            fig_metrics = px.bar(
                prof_metrics_melt,
                x="专业",
                y="指标均值",
                color="指标类型",
                barmode="group",
                title="各专业学习指标均值对比（学习时长/出勤率/期末分数）",
                labels={"专业": "专业名称", "指标均值": "指标平均值"}
            )
            fig_metrics.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig_metrics, use_container_width=True)
        with col_right:
            st.markdown("##### 详细数据")
            st.dataframe(prof_metrics,use_container_width=True)
    
        '--------------------------------------'


    # ---------------------- 模块3：各专业出勤率分布（彩色柱状图） ----------------------
    with st.container():
        st.subheader("🍓3. 各专业上课出勤率分布")
       
        col_left, col_right = st.columns([0.7,0.3])
        with col_left:
            attendance_prof = df.groupby("专业")["上课出勤率"].mean().round(3).reset_index()
            attendance_prof["上课出勤率"] = attendance_prof["上课出勤率"] * 100 
            
            fig_attendance = px.bar(
                attendance_prof,
                x="专业",
                y="上课出勤率",
                color="上课出勤率",
                color_continuous_scale=px.colors.sequential.Reds,
                title="各专业上课出勤率（%）",
                labels={"专业": "专业名称", "上课出勤率": "出勤率（%）"}
            )
            fig_attendance.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig_attendance, use_container_width=True)
        with col_right:
            st.markdown("##### 出勤率排名")
            st.dataframe(attendance_prof,use_container_width=True)
    '-----------------------------------------'


    # ---------------------- 模块4：大数据管理专业专项分析（横向柱状图） ----------------------
    with st.container():
        st.subheader("🍍4. 大数据管理专业专项分析")
        
        bigdata_df = df[df["专业"] == "大数据管理"]
        if not bigdata_df.empty:
            
            bigdata_metrics = bigdata_df[numeric_cols].mean().round(2).reset_index()
            bigdata_metrics.columns = ["考核指标", "指标均值"]
           
            fig_bigdata = px.bar(
                bigdata_metrics,
                y="考核指标",
                x="指标均值",
                orientation="h",
                color="考核指标",
                color_discrete_sequence=px.colors.qualitative.Set3,
                title="大数据管理专业各指标均值",
                labels={"指标均值": "指标平均值"}
            )
            st.plotly_chart(fig_bigdata, use_container_width=True)
        else:
            st.warning("暂无大数据管理专业数据")
            
    '--------------------------------------'
    
# ---------------------- 页面3：成绩预测 ----------------------
else:
    st.set_page_config(page_title="期末成绩预测", layout="wide", page_icon="📊")
    st.title("⛲期末成绩预测")
    st.markdown("---")
    
    
    df = pd.read_csv("student_data_adjusted_rounded.csv")
    
    
    def train_pred_model():
        X = df[["每周学习时长（小时）", "上课出勤率", "期中考试分数", "作业完成率"]]
        y = df["期末考试分数"]
        model = LinearRegression()
        model.fit(X, y)
        return model

    model = train_pred_model()

    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader('🤓 学号')
        student_id = st.selectbox("学号", df["学号"].unique())
        
        st.subheader('😺 性别')
        gender = st.selectbox(
            '选择性别',
            ['男', '女'],
            label_visibility='collapsed'
        )
        
        st.subheader('💫 专业')
        major = st.selectbox(
            '请选择你的专业',
            ['工商管理', '人工智能','财务管理','电子商务','大数据管理'],
            label_visibility='collapsed'
        )
        
    
    with c2:
        st.subheader("输入学生学习信息")
        with st.form("pred_form"):
            hours = st.slider(
                '每周学习时长（小时）',
                10, 200,
                key="hours"
            )
            attendance = st.slider(
                '上课出勤率',
                0.6, 1.0,
                key="attendance"
            )
            mid_score = st.slider(
                '期中考试分数',
                40, 100,
                key="mid_score"
            )
            homework_rate = st.slider(
                '作业完成率',
                0.5, 1.0,
                key="homework_rate"
            )
            submit_btn = st.form_submit_button("提交预测")
    
    st.markdown('***')
    v1, v2 = st.columns([1, 2])
    
    
    if submit_btn:
        try:
            input_features = np.array([[hours, attendance, mid_score, homework_rate]])
            pred_score = model.predict(input_features)[0].round(2)
            
            
            if pred_score > 100:
                pred_score = 100.0
            
            with v1:
                st.subheader("💡预测结果")
                
            with v2:
                st.success(f"预测期末成绩：{pred_score}分")
                

                if pred_score >= 80:
                    st.image(
                        "https://img.tukuppt.com/png_preview/00/45/15/RUf4vRM7vd.jpg!/fw/300", 
                        use_container_width=True
                    )
                    st.markdown("**学习建议：保持当前状态，继续巩固知识！**")
                elif pred_score >= 60:
                    st.image(
                        "https://preview.qiantucdn.com/agency/dt/xsj/1y/ob/ow.jpg!w1024_new_small_1", 
                        use_container_width=True
                    )
                    st.info("**学习建议：表现不错，继续努力可以更上一层楼！**")
                else:
                    st.image(
                        "https://bpic.588ku.com/element_origin_min_pic/20/08/20/a21a9296ef6fcfdec6a242ae311d8902.jpg", 
                        use_container_width=True
                    )
                    st.warning("建议增加学习时长，提升课堂参与度，及时复习巩固知识~")
                    
        except Exception as e:
            st.error(f"预测失败：{str(e)}")
