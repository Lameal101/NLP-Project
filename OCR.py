import easyocr


def get_text(image,language='en'):
    reader = easyocr.Reader([language],gpu = True) # this needs to run only once to load the model into memory

    detailed_text = reader.readtext(image)

    text = reader.readtext(image,detail = 0)

    return [detailed_text, text]