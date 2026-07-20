import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


# page setup

st.set_page_config(
    page_title="FruitFreshness AI",
    page_icon="🍎",
    layout="wide"
)


# load model

interpreter = tf.lite.Interpreter( model_path="fruit_freshness_model.tflite")

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()

output_details = interpreter.get_output_details()

class_names = [
    "fresh_apple",
    "fresh_banana",
    "fresh_bellpepper",
    "fresh_carrot",
    "fresh_cucumber",
    "fresh_grape",
    "fresh_guava",
    "fresh_jujube",
    "fresh_mango",
    "fresh_orange",
    "fresh_pomegranate",
    "fresh_potato",
    "fresh_strawberry",
    "fresh_tomato",
    "rotten_apple",
    "rotten_banana",
    "rotten_bellpepper",
    "rotten_carrot",
    "rotten_cucumber",
    "rotten_grape",
    "rotten_guava",
    "rotten_jujube",
    "rotten_mango",
    "rotten_orange",
    "rotten_pomegranate",
    "rotten_potato",
    "rotten_strawberry",
    "rotten_tomato"
]

if "login" not in st.session_state:
    st.session_state.login = False

# login page design

if not st.session_state.login:

    st.title( "🍎 FruitFreshness AI")

    st.subheader( "Fruit Freshness Detection System")
        
    st.write("Smart fruit quality analysis using Deep Learning and Computer Vision.")

    st.divider()



    # login form

    login1, login2, login3 = st.columns( [1,2,1])
   
    with login2:

        st.subheader("🔐 User Login")

        username = st.text_input("Enter Username", key="login_username")
            
        password = st.text_input("Enter Password",type="password", key="login_password")
        
        if st.button(
            "Login",
            use_container_width=True
        ):

            if username == "admin" and password == "1234":

                st.session_state.login = True

                st.success("Login Successful 🍎")

                st.rerun()

            else:

                st.error("Incorrect Username or Password")

    st.divider()

    # fruit design

    st.subheader( "🍓 Fresh • Healthy • AI Powered")

    img1, img2, img3 = st.columns([1,1,1])

    with img1:
        st.image("https://images.unsplash.com/photo-1560806887-1e4cd0b6cbd6?w=700",caption="Fresh Apple",use_container_width=True)       

    with img2:
        st.image("https://images.unsplash.com/photo-1571771894821-ce9b6c11b08e?w=700",caption="Fresh Banana",use_container_width=True)
                  
    with img3:
        st.image( "https://images.unsplash.com/photo-1610832958506-aa56368176cf?w=700",caption="Healthy Fruits",use_container_width=True)

# main application design

else:

    st.title( "🍎 FruitFreshness AI")
       
    st.write( "AI-powered fruit freshness inspection system")
       
    # tabs

    tab1, tab2, tab3 = st.tabs(["📷 Detection","🍎 Fruit Guide","🤖 About AI"])
        
    # output tab

    with tab1:

        st.header( "📷 Fruit Detection Studio")

        st.write("Upload fruit image or capture using camera.")

    col1, col2 = st.columns(2)

    image = None

    with col1:

        st.subheader( "📷 Fruit Image")

        uploaded_image = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

        camera_image = st.camera_input("Capture Image")

        if uploaded_image:

            image = uploaded_image

        elif camera_image:

            image = camera_image

        if image:

            st.image( image,caption="Selected Fruit Image",width=350)


    with col2:

        st.subheader("🏭 Quality Inspection Report")

        if image:

            if st.button("🔍 Analyze Freshness"):

                img = Image.open(image).convert("RGB")
                img = img.resize((128,128))
                img = np.array(img)
                img = img.astype( "float32")/255.0

                img = np.expand_dims( img,axis=0)

                interpreter.set_tensor(input_details[0]["index"],img)
                    
                interpreter.invoke()

                prediction = interpreter.get_tensor(output_details[0]["index"])

                predicted_class = np.argmax(  prediction)

                result = class_names[predicted_class]
                fruit_name = result.split("_")[1].title()
                status = result.split("_")[0].title()

                st.success( f"""🏭 Inspection Completed

                    Product:
                    {fruit_name}

                    Decision:
                    {status}

                    Technology:
                    Computer Vision

                    Model:
                    CNN Classifier

                    Recommendation:
                    {"Suitable for consumption" if status=="Fresh" else "Avoid consumption"}
                    """
                )

        else:

            st.info(
                """
                🏭 Quality Inspection Report

                Product:
                Waiting for image...

                Inspection:
                Automatic AI Analysis

                Technology:
                Computer Vision

                Model:
                CNN Classifier
                
                Decision:
                Waiting for prediction
                """
            )
    # fruit guide 

    with tab2:
        st.header( "🍎 Fruit Freshness Guide")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.success(
                """
                🍏 Fresh Fruit

                ✓ Bright colour

                ✓ Firm texture

                ✓ Good smell
                """
            )

        with col2:

            st.warning(
                """
                ⚠ Rotten Fruit

                • Dark spots

                • Soft texture

                • Bad smell
                """
            )


        with col3:

            st.info(
                """
                🌱 Storage Tips

                • Cool place

                • Avoid moisture

                • Clean properly
                """
            )

    with tab3:

        st.header("🤖 About AI")

        st.write(
            """
            This application uses CNN
            (Convolutional Neural Network)
            for fruit freshness detection.

            Working Process:

            🍎 Image Input
            ↓
            🖼 Image Preprocessing
            ↓
            🧠 CNN Deep Learning Model
            ↓
            ✅ Freshness Prediction

            The system helps users identify
            whether fruits are fresh or rotten
            using Artificial Intelligence.
            """
        )

    st.divider()

    # logout

    if st.button("Logout"):

        st.session_state.login = False

        st.rerun()    

