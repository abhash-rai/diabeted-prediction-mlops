
User needs to enter this:
```bash
mkdir -p ./dags ./logs ./plugins ./jupyter_notebooks && sudo chown -R $USER ./dags ./logs ./plugins ./jupyter_notebooks
```

guide:
https://www.dataquest.io/blog/setting-up-apache-airflow-with-docker-locally-part-i/

Set privilege:
$ docker exec -it mlops-mariadb-columnstore-1 mariadb -u root -p

