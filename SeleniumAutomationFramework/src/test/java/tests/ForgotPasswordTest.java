package tests;

import org.openqa.selenium.Alert;
import pages.HomePage;
import pages.LoginPage;
import pages.ForgotPasswordPage;
import config.ConfigReader;
import utils.ExcelUtils;
import base.BaseTest;

public class ForgotPasswordTest extends BaseTest {

    public static void main(String[] args) {
        ForgotPasswordTest forgot = new ForgotPasswordTest();
        forgot.setUp("ForgotPasswordTest");

        try {
            HomePage homePage = new HomePage(forgot.driver);
            homePage.clickSignIn();
            forgot.test.info("Clicked Sign In");

            LoginPage loginPage = new LoginPage(forgot.driver);
            loginPage.clickForgotPassword();
            forgot.test.info("Clicked Forgot Password");

            ForgotPasswordPage forgotPage = new ForgotPasswordPage(forgot.driver);
            forgotPage.clickNext();
            forgot.test.info("Clicked Next without entering email");

            String expectedAlert = ConfigReader.getProperty("expectedForgotAlert");
            Alert alert = forgot.driver.switchTo().alert();
            String actualAlert = alert.getText();

            String result;
            if (actualAlert.trim().contains(expectedAlert)) {
                result = "PASS";
                alert.accept();
            } else {
                result = "FAIL";
                alert.accept();
                forgot.captureFailure("ForgotPasswordTest_Failure");
            }

            String testCaseId = "TC_Forgot_01";

            
            String resultLine = "TestCaseID=" + testCaseId + "\n"
                    + "Email=\n"
                    + "ExpectedAlert=" + expectedAlert + "\n"
                    + "ActualAlert=" + actualAlert + "\n"
                    + "Result=" + result;

            System.out.println(resultLine);

            
            if ("PASS".equals(result)) {
                forgot.test.pass(resultLine);
            } else {
                forgot.test.fail(resultLine);
            }

            
            ExcelUtils.writeForgotPasswordResult(
                1, testCaseId, "", expectedAlert, actualAlert, result
            );

        } catch (Exception e) {
            forgot.test.fail("Exception occurred: " + e.getMessage());
            forgot.captureFailure("ForgotPasswordTest_Exception");
        } finally {
            forgot.tearDown();
        }
    }
}
