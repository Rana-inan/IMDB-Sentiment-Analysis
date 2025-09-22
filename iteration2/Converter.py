import csv
import json

# CSV dosyasından veriyi oku ve JSON formatına dönüştür
input_file = "test.csv"
output_file = "testj.json"

json_data = []

try:
    with open(input_file, mode='r', encoding='utf-8') as csv_file:
        csv_reader = csv.reader(csv_file)
        for row in csv_reader:
            if len(row) == 2:  # Her satırın yorum ve duygu içermesi bekleniyor
                json_data.append({
                    "comment": row[0].replace("<br />", " ").replace("\n", " "),  # <br />, \n ve \ karakterlerini kaldırıyoruz.
                    "sentiment": row[1]
                })

    # JSON dosyasına kaydetme
    with open(output_file, mode='w', encoding='utf-8') as json_file:
        json.dump(json_data, json_file, ensure_ascii=False, indent=4)

    print(f"Veri seti başarıyla JSON formatına dönüştürüldü ve '{output_file}' dosyasına kaydedildi.")

except FileNotFoundError:
    print(f"Hata: '{input_file}' dosyası bulunamadı.")
except Exception as e:
    print(f"Bir hata oluştu: {e}")
