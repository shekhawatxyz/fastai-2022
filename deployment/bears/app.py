from fastai.vision.all import *
import gradio as gr

learn = load_learner("export.pkl")
categories = learn.dls.vocab


def classify_image(img):
    pred, idx, probs = learn.predict(PILImage.create(img))
    return dict(zip(categories, map(float, probs)))


demo = gr.Interface(
    fn=classify_image, inputs=gr.Image(type="pil"), outputs=gr.Label(num_top_classes=3)
)

demo.launch()
