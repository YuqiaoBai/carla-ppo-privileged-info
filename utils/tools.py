import os


def check_exist(local_path):
    if not os.path.exists(local_path):
        os.makedirs(local_path)
