package utils;

import java.io.*;
import java.util.*;
import org.apache.log4j.Logger;
import org.apache.poi.ss.usermodel.*;
import org.apache.poi.xssf.usermodel.XSSFWorkbook;

public class ExcelUtils {
    private static final Logger log = Logger.getLogger(ExcelUtils.class);
    private static String filePath = "src/main/resources/testdata.xlsx";

    // Get workbook from file, or create new if not found
    private static Workbook getWorkbook() throws IOException {
        File file = new File(filePath);
        if (file.exists()) {
            try (FileInputStream fis = new FileInputStream(file)) {
                return new XSSFWorkbook(fis);
            }
        } else {
            log.warn("Excel file not found, creating new workbook: " + filePath);
            return new XSSFWorkbook();
        }
    }

    // Get row data as key-value pairs from a sheet
    public static Map<String, String> getRowData(String sheetName, int rowNum) {
        Map<String, String> data = new HashMap<>();
        try (Workbook workbook = getWorkbook()) {
            Sheet sheet = workbook.getSheet(sheetName);
            if (sheet == null) {
                log.error("Sheet not found: " + sheetName);
                return data;
            }
            Row header = sheet.getRow(0);
            Row row = sheet.getRow(rowNum);
            if (header == null || row == null) {
                log.error("Header or row not found for sheet " + sheetName + ", row " + rowNum);
                return data;
            }
            for (int i = 0; i < header.getLastCellNum(); i++) {
                String key = header.getCell(i).getStringCellValue();
                Cell cell = row.getCell(i);
                String value = (cell == null) ? "" : cell.toString();
                data.put(key, value);
            }
        } catch (IOException e) {
            log.error("Error reading Excel data", e);
        }
        return data;
    }

    // Write principal and interest results into Excel
    public static void writeResult(String sheetName, int rowNum, String principal, String interestAmt) {
        try {
            Workbook workbook = getWorkbook();
            Sheet sheet = workbook.getSheet(sheetName);
            if (sheet == null) {
                sheet = workbook.createSheet(sheetName);
                log.warn("Created missing sheet: " + sheetName);
            }

            Row header = sheet.getRow(0);
            if (header == null) header = sheet.createRow(0);

            int principalCol = findOrCreateColumn(header, "Principal Amount");
            int interestCol  = findOrCreateColumn(header, "Interest Amount");

            Row row = sheet.getRow(rowNum);
            if (row == null) row = sheet.createRow(rowNum);

            setCellValue(row, principalCol, principal);
            setCellValue(row, interestCol, interestAmt);

            try (FileOutputStream fos = new FileOutputStream(filePath)) {
                workbook.write(fos);
            }
            workbook.close();
            log.info("Excel results written to " + filePath);
        } catch (IOException e) {
            log.error("Error writing Excel result", e);
        }
    }

    // Find column by name or create if missing
    private static int findOrCreateColumn(Row header, String name) {
        int last = header.getLastCellNum() == -1 ? 0 : header.getLastCellNum();
        for (int i = 0; i < last; i++) {
            Cell c = header.getCell(i);
            if (c != null && name.equalsIgnoreCase(c.getStringCellValue())) return i;
        }
        Cell newCell = header.createCell(last);
        newCell.setCellValue(name);
        return last;
    }

    // Set cell value in a row
    private static void setCellValue(Row row, int colIndex, String value) {
        Cell cell = row.getCell(colIndex);
        if (cell == null) cell = row.createCell(colIndex);
        cell.setCellValue(value);
    }

    // Get all rows from a sheet as list of maps
    public static List<Map<String, String>> getAllRows(String sheetName) {
        List<Map<String, String>> rows = new ArrayList<>();
        try (Workbook workbook = getWorkbook()) {
            Sheet sheet = workbook.getSheet(sheetName);
            if (sheet == null) {
                log.error("Sheet not found: " + sheetName);
                return rows;
            }
            Row header = sheet.getRow(0);
            if (header == null) {
                log.error("Header row not found for sheet " + sheetName);
                return rows;
            }
            for (int i = 1; i <= sheet.getLastRowNum(); i++) {
                Row row = sheet.getRow(i);
                if (row == null) continue;
                Map<String, String> data = new HashMap<>();
                for (int j = 0; j < header.getLastCellNum(); j++) {
                    String key = header.getCell(j).getStringCellValue();
                    Cell cell = row.getCell(j);
                    String value = (cell == null) ? "" : cell.toString();
                    data.put(key, value);
                }
                rows.add(data);
            }
        } catch (IOException e) {
            log.error("Error reading Excel data", e);
        }
        return rows;
    }
}
