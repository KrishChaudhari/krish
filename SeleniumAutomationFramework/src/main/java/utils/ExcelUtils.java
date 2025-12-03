package utils;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import config.ConfigReader;
import org.apache.poi.ss.usermodel.*;
import org.apache.poi.xssf.usermodel.XSSFWorkbook;

public class ExcelUtils {
    private static String filePath = ConfigReader.getProperty("excelPath"); 

    
    private static Workbook getWorkbook() throws IOException {
        File file = new File(filePath);
        if (file.exists()) {
            try (FileInputStream fis = new FileInputStream(file)) {
                return new XSSFWorkbook(fis);
            }
        } else {
            return new XSSFWorkbook();
        }
    }

    
    public static void writeLoginResult(int rowNum, String testCaseID,
                                        String rediffID, String password,
                                        String expectedAlert, String actualAlert,
                                        String result) {
        writeRow("LoginTest", rowNum,
                new String[]{"TestCaseID","Rediffmail ID","Password","expectedAlert","actualAlert","Result"},
                new String[]{testCaseID, rediffID, password, expectedAlert, actualAlert, result});
    }

    
    public static void writeForgotPasswordResult(int rowNum, String testCaseID,
                                                 String rediffID,
                                                 String expectedAlert, String actualAlert,
                                                 String result) {
        writeRow("ForgotPasswordTest", rowNum,
                new String[]{"TestCaseID","Rediffmail ID","expectedAlert","actualAlert","Result"},
                new String[]{testCaseID, rediffID, expectedAlert, actualAlert, result});
    }

   
    public static void writePrivacyPolicyResult(int rowNum, String testCaseID,
                                                String expectedUrl, String actualUrl,
                                                String openedInNewTab, String result) {
        writeRow("PrivacyPolicyTest", rowNum,
                new String[]{"TestCaseID","ExpectedUrl","ActualUrl","OpenedInNewTab","Result"},
                new String[]{testCaseID, expectedUrl, actualUrl, openedInNewTab, result});
    }

    
    private static void writeRow(String sheetName, int rowNum,
                                 String[] headers, String[] values) {
        try {
            Workbook workbook = getWorkbook();
            Sheet sheet = workbook.getSheet(sheetName);

            if (sheet == null) {
                sheet = workbook.createSheet(sheetName);
                Row header = sheet.createRow(0);
                for (int i = 0; i < headers.length; i++) {
                    header.createCell(i).setCellValue(headers[i]);
                }
            }

            Row row = sheet.getRow(rowNum);
            if (row == null) {
                row = sheet.createRow(rowNum);
            }

            for (int i = 0; i < values.length; i++) {
                row.createCell(i).setCellValue(values[i]);
            }

            try (FileOutputStream fos = new FileOutputStream(filePath)) {
                workbook.write(fos);
            }
            workbook.close();

        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}
