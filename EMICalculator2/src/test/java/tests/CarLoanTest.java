package tests;

import base.BaseTest;
import com.aventstack.extentreports.Status;
import org.apache.log4j.Logger;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;
import pages.CarLoanPage;
import utils.ExcelUtils;
import utils.RetryAnalyzer;

import java.util.*;

public class CarLoanTest extends BaseTest {
    private static final Logger log = Logger.getLogger(CarLoanTest.class);

    // DataProvider: fetch test data from Excel sheet "CarLoan"
    @DataProvider(name = "carLoanData")
    public Object[][] carLoanData() {
        List<Map<String,String>> rows = ExcelUtils.getAllRows("CarLoan");
        Object[][] data = new Object[rows.size()][1];
        for (int i = 0; i < rows.size(); i++) {
            data[i][0] = rows.get(i);
        }
        return data;
    }

    // Test method for Car Loan calculation
    @Test(dataProvider = "carLoanData", retryAnalyzer = RetryAnalyzer.class)
    public void testCarLoan(Map<String, String> data) {
        try {
            CarLoanPage carLoan = new CarLoanPage(driver);
            log.info("Opening Car Loan tab");
            carLoan.openCarLoanTab();

            // Input values from Excel
            carLoan.setLoanAmount(data.get("LoanAmount"));
            carLoan.setLoanInterest(data.get("Interest Rate"));
            carLoan.setLoanTenure(data.get("Tenure"));
            carLoan.selectLoanScheme();
            carLoan.scrollToYear2026();
            carLoan.clickYear2025();

            // Extract results
            String[] values = carLoan.getFirstMonthRow2025();
            log.info("Extracted Principal=" + values[0] + ", Interest=" + values[1]);

            // Write results back to Excel
            ExcelUtils.writeResult("CarLoan", 1, values[0], values[1]);

            test.log(Status.PASS, "Car Loan -> Principal: " + values[0] + " | Interest: " + values[1]);

        } catch (Exception e) {
            test.log(Status.FAIL, "Car Loan Test Failed: " + e.getMessage());
            log.error("Car Loan Test Failed", e);
            Assert.fail("Car Loan Test Failed", e);
        }
    }
}
